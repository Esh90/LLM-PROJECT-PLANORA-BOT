# Stage 3: supervised fine-tuning (SFT) in the ChatML format.
#
# Settings come from the RUN dict (or --run JSON):
#   init   "base" for Qwen/Qwen2.5-0.5B itself (direct SFT), or the name of a CPT run whose
#          checkpoint is attached as a Kaggle kernel source (CPT followed by SFT)
#
# Method notes:
# * Every example is rendered with Qwen's ChatML layout:
#     <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n
#   The loss is computed only on the assistant reply and its closing <|im_end|> (so the model learns
#   when to stop); system and user tokens are masked with -100.
# * Length buckets (256 / 512 / 1,024 tokens): examples are padded only to their bucket, micro-batch
#   size scales so each micro-batch holds about the same number of tokens, and the fixed shapes keep
#   torch.compile from recompiling. Examples longer than 1,024 tokens are dropped and counted.
# * Same data, order, hyperparameters and seed for every SFT run, so the direct-SFT vs CPT+SFT
#   comparison (experimental question 2) differs only in the starting checkpoint.
# * fp32 master weights, fp16 autocast, dynamic loss scaling, 8-bit AdamW, cosine schedule, DDP on
#   two GPUs (the script relaunches itself under torchrun).
#
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import argparse
import glob
import json
import math
import os
import subprocess
import time

RUN = {
    "name": "sft_debug",
    "init": "base",
    "epochs": 2,
    "peak_lr": 3e-5,
    "warmup_frac": 0.03,
    "min_lr_frac": 0.1,
    "weight_decay": 0.0,
    "tokens_per_micro": 4096,
    "accum": 4,
    "buckets": [256, 512, 1024],
    "max_examples": 0,
    "eval_every": 100,
    "seed": 1234,
    "compile": True,
    "grad_ckpt": True,
}


# runs to execute one after another when the script is started without --run (filled in by make_kernel.py)
QUEUE = [{'name': 'S0_direct', 'init': 'base', 'epochs': 2, 'peak_lr': 2e-05, 'tokens_per_micro': 4096, 'accum': 4, 'eval_every': 100, 'seed': 1234}, {'name': 'S1_cpt', 'init': 'A3_u75', 'epochs': 2, 'peak_lr': 2e-05, 'tokens_per_micro': 4096, 'accum': 4, 'eval_every': 100, 'seed': 1234}]


def find_one(pattern):
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def model_path(init):
    if init == "base":
        return "Qwen/Qwen2.5-0.5B"
    return os.path.dirname(find_one(f"/kaggle/input/**/{init}/model/config.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    if not args.run and QUEUE:
        import sys
        for cfg in QUEUE:
            code = subprocess.call([sys.executable, __file__, "--run", json.dumps(cfg)])
            print(f"run {cfg.get('name')} finished with exit code {code}", flush=True)
            if code != 0:
                raise SystemExit(code)
        return
    run = dict(RUN)
    if args.run:
        run.update(json.loads(args.run))

    if "LOCAL_RANK" not in os.environ:
        import sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
        import torch
        if torch.cuda.device_count() > 1:
            cmd = ["torchrun", f"--nproc_per_node={torch.cuda.device_count()}", __file__, "--run", json.dumps(run)]
            raise SystemExit(subprocess.call(cmd))

    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda")
    master = rank == 0
    out_dir = f"/kaggle/working/{run['name']}"
    os.makedirs(out_dir, exist_ok=True)

    def log(*a):
        if master:
            print(*a, flush=True)

    path = model_path(run["init"])
    tok = AutoTokenizer.from_pretrained(path)
    im_start, im_end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
    nl = tok.encode("\n", add_special_tokens=False)

    def encode(msgs):
        ids, labels = [], []
        for m in msgs:
            head = [im_start] + tok.encode(m["role"] + "\n", add_special_tokens=False)
            body = tok.encode(m["content"], add_special_tokens=False) + [im_end]
            ids += head + body + nl
            if m["role"] == "assistant":
                labels += [-100] * len(head) + body + [-100] * len(nl)
            else:
                labels += [-100] * (len(head) + len(body) + len(nl))
        return ids, labels

    def load(split):
        f = find_one(f"/kaggle/input/**/sft_{split}.jsonl")
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        if run["max_examples"] and split == "train":
            rows = rows[: run["max_examples"]]
        data, dropped = [], 0
        for r in rows:
            ids, lab = encode(r["messages"])
            if len(ids) > run["buckets"][-1]:
                dropped += 1
                continue
            data.append((ids, lab, r.get("lang", "?")))
        return data, dropped

    train, dropped = load("train")
    val, _ = load("val")
    log(f"SFT {run['name']} from {path}: {len(train):,} train examples ({dropped} longer than "
        f"{run['buckets'][-1]} dropped), {len(val):,} val")

    def bucket_of(n):
        return next(b for b in run["buckets"] if n <= b)

    def make_micro(data, seed):
        rng = np.random.default_rng(seed)
        groups = {}
        for i, (ids, _, _) in enumerate(data):
            groups.setdefault(bucket_of(len(ids)), []).append(i)
        micro = []
        for b, idx in groups.items():
            idx = [idx[j] for j in rng.permutation(len(idx))]
            size = max(1, run["tokens_per_micro"] // b)
            micro += [(b, idx[s:s + size]) for s in range(0, len(idx), size) if len(idx[s:s + size]) == size]
        return [micro[j] for j in rng.permutation(len(micro))]

    def tensors(data, b, idx):
        x = torch.full((len(idx), b), pad_id, dtype=torch.long)
        y = torch.full((len(idx), b), -100, dtype=torch.long)
        att = torch.zeros((len(idx), b), dtype=torch.long)
        for r, i in enumerate(idx):
            ids, lab, _ = data[i]
            x[r, :len(ids)] = torch.tensor(ids)
            y[r, :len(lab)] = torch.tensor(lab)
            att[r, :len(ids)] = 1
        return x.to(dev), y.to(dev), att.to(dev)

    per_step = run["accum"] * world
    schedules = [make_micro(train, run["seed"] + e) for e in range(run["epochs"])]
    steps_per_epoch = min(len(s) for s in schedules) // per_step
    steps = steps_per_epoch * run["epochs"]
    log(f"{steps_per_epoch} steps per epoch, {steps} steps, about {run['tokens_per_micro'] * per_step:,} padded tokens per step")

    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev)
    if run["grad_ckpt"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    wrapped = DDP(model, device_ids=[dev.index]) if ddp else model
    fwd = torch.compile(wrapped) if run["compile"] else wrapped
    import bitsandbytes as bnb
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    opt = bnb.optim.AdamW8bit([{"params": decay, "weight_decay": run["weight_decay"]},
                               {"params": other, "weight_decay": 0.0}], lr=run["peak_lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
    warm = max(1, int(steps * run["warmup_frac"]))

    def lr_at(s):
        if s < warm:
            return run["peak_lr"] * (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        lo = run["peak_lr"] * run["min_lr_frac"]
        return lo + 0.5 * (run["peak_lr"] - lo) * (1 + math.cos(math.pi * p))

    @torch.no_grad()
    def evaluate(cap=300):
        # one example at a time: with a 160k vocabulary, 8 x 1,024 logits alone take about 5 GB.
        # During training at most `cap` examples per language are used; the final check uses all.
        model.eval()
        torch.cuda.empty_cache()
        res = {}
        for lang in ["ur", "en"]:
            sub = [i for i, d in enumerate(val) if d[2] == lang]
            if cap:
                sub = sub[:cap]
            mine = sub[rank::world]
            tot = torch.zeros((), device=dev)
            cnt = torch.zeros((), device=dev)
            for i in mine:
                ids, lab, _ = val[i]
                x = torch.tensor([ids], device=dev)
                y = torch.tensor([lab], device=dev)
                n = (y[:, 1:] != -100).sum()
                if n == 0:
                    continue
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=x, labels=y).loss.float()
                tot += loss * n
                cnt += n
            if ddp:
                dist.all_reduce(tot)
                dist.all_reduce(cnt)
            res[lang] = round((tot / cnt.clamp(min=1)).item(), 4)
        model.train()
        torch.cuda.empty_cache()
        return res

    history = {"run": run, "init_path": path, "train": [], "val": [], "dropped_long": dropped}
    v = evaluate()
    history["val"].append({"step": 0, **v})
    log(f"step 0 val loss {v}")
    t0 = time.time()
    model.train()
    for step in range(steps):
        epoch, s_in = divmod(step, steps_per_epoch)
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        micro = schedules[epoch][s_in * per_step:(s_in + 1) * per_step][rank::world]
        loss_sum = 0.0
        for a, (b, idx) in enumerate(micro):
            x, y, att = tensors(train, b, idx)
            ctx = wrapped.no_sync() if (ddp and a < len(micro) - 1) else _null()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = fwd(input_ids=x, attention_mask=att, labels=y).loss / len(micro)
                scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if master and (step % 10 == 0 or step == steps - 1):
            history["train"].append({"step": step + 1, "epoch": epoch, "loss": round(loss_sum, 4), "lr": lr,
                                     "grad_norm": round(float(gnorm), 3)})
            log(f"step {step + 1}/{steps} ep {epoch} loss {loss_sum:.4f} lr {lr:.2e} gnorm {float(gnorm):.2f} "
                f"{(time.time() - t0) / 60:.1f} min")
        if (step + 1) % run["eval_every"] == 0 or step == steps - 1:
            v = evaluate(cap=0 if step == steps - 1 else 300)
            history["val"].append({"step": step + 1, **v})
            log(f"step {step + 1} val loss {v}")
            if master:
                json.dump(history, open(f"{out_dir}/history.json", "w"), indent=1)

    history["minutes"] = round((time.time() - t0) / 60, 1)
    if master:
        json.dump(history, open(f"{out_dir}/history.json", "w"), indent=1)
        model.config.use_cache = True
        model.generation_config.eos_token_id = [im_end, pad_id]
        model.generation_config.pad_token_id = pad_id
        model.to(torch.bfloat16).save_pretrained(f"{out_dir}/model", safe_serialization=True)
        tok.save_pretrained(f"{out_dir}/model")
        log(f"done in {history['minutes']} min")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
