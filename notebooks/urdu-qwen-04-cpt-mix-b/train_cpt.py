# Stage 2: continual pre-training (CPT) of Qwen2.5-0.5B on a mixed Urdu-English token stream.
#
# One script for every CPT run; settings come from the RUN dict at the top (or --run JSON).
#   tokenizer     "orig" (Qwen2.5) or "ext" (Qwen2.5 + 8,800 Urdu tokens from our Assignment 1 BPE)
#   urdu_share    fraction of training rows taken from the Urdu stream; the rest is English replay
#   tokens        total training tokens (rows x seq_len), the same for runs we want to compare
#
# Method notes (the parts an examiner is likely to ask about):
# * Data: flat token streams from 01_data_prep (documents joined with <|endoftext|>) are cut into
#   non-overlapping 1,024-token rows. A seeded shuffle decides which rows are Urdu and which English,
#   so the mix is exact at every point of training, not only on average.
# * Full fine-tuning in fp32 master weights with fp16 autocast and dynamic loss scaling (T4 has no
#   fast bf16). Optimizer: 8-bit AdamW when the benchmark showed it frees memory for larger batches.
# * Learning rate: linear re-warm to the peak, then cosine decay to 10% of peak (re-warming and
#   re-decaying is the standard recipe for continual pre-training of an already-annealed model).
# * Extended vocabulary: new embedding rows start as the mean of the Qwen sub-token embeddings that
#   spell the same bytes, so the model starts from a sensible point instead of noise. The first
#   embed_warmup steps train only the (tied) embedding matrix, so new rows settle before the
#   transformer layers start moving; the rest is full fine-tuning.
# * Validation loss on held-out Urdu (Assignment 1 val split) and English (FineWeb-Edu) every
#   eval_every steps, reported as loss, perplexity and bits per byte.
# * Two GPUs with DistributedDataParallel; the script relaunches itself under torchrun.
# * torch.compile on top of DDP: our T4 benchmark measured 3,115 vs 1,825 tokens/s per GPU.
#
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

RUN = {
    "name": "debug",
    "tokenizer": "orig",
    "urdu_share": 0.75,
    "tokens": 2_000_000,
    "seq_len": 1024,
    "micro_batch": 4,
    "global_batch_rows": 32,
    "peak_lr": 1e-4,
    "warmup_frac": 0.05,
    "min_lr_frac": 0.1,
    "weight_decay": 0.1,
    "embed_warmup_steps": 0,
    "embed_warmup_lr": 5e-4,
    "grad_ckpt": True,
    "adam8bit": True,
    "compile": True,
    "eval_every": 50,
    "eval_rows": 96,
    "seed": 1234,
    "save": True,
}


# runs to execute one after another when the script is started without --run (filled in by make_kernel.py)
QUEUE = [{'name': 'A3_u75', 'tokenizer': 'orig', 'urdu_share': 0.75, 'tokens': 20000000, 'peak_lr': 0.0001, 'global_batch_rows': 32, 'micro_batch': 4, 'eval_every': 100, 'eval_rows': 96, 'seed': 1234, 'save': True}, {'name': 'A4_u50', 'tokenizer': 'orig', 'urdu_share': 0.5, 'tokens': 20000000, 'peak_lr': 0.0001, 'global_batch_rows': 32, 'micro_batch': 4, 'eval_every': 100, 'eval_rows': 96, 'seed': 1234, 'save': True}]


def find_data():
    meta = glob.glob("/kaggle/input/**/meta.json", recursive=True)
    if not meta:
        raise SystemExit("data prep output (meta.json) not found under /kaggle/input")
    return os.path.dirname(meta[0])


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
        n = torch.cuda.device_count()
        if n > 1:
            cmd = ["torchrun", f"--nproc_per_node={n}", __file__, "--run", json.dumps(run)]
            raise SystemExit(subprocess.call(cmd))

    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForCausalLM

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

    data_dir = find_data()
    meta = json.load(open(f"{data_dir}/meta.json"))
    tk = run["tokenizer"]
    seq = run["seq_len"]

    def rows_of(name):
        arr = np.memmap(f"{data_dir}/{name}_{tk}.bin", dtype=np.uint32, mode="r")
        n = len(arr) // seq
        return arr[: n * seq].reshape(n, seq)

    urdu, eng = rows_of("urdu_train"), rows_of("eng_train")
    urdu_val, eng_val = rows_of("urdu_val"), rows_of("eng_val")
    total_rows = run["tokens"] // seq
    n_urdu = int(round(total_rows * run["urdu_share"]))
    n_eng = total_rows - n_urdu
    if n_urdu > len(urdu) or n_eng > len(eng):
        raise SystemExit(f"not enough data: need {n_urdu} urdu / {n_eng} english rows, have {len(urdu)} / {len(eng)}")
    rng = np.random.default_rng(run["seed"])
    urdu_idx = rng.permutation(len(urdu))[:n_urdu]
    eng_idx = rng.permutation(len(eng))[:n_eng]
    schedule = np.array([(0, i) for i in urdu_idx] + [(1, i) for i in eng_idx], dtype=np.int64)
    schedule = schedule[rng.permutation(len(schedule))]

    gb = run["global_batch_rows"]
    mb = run["micro_batch"]
    accum = gb // (mb * world)
    assert accum >= 1 and accum * mb * world == gb, "global batch must divide by micro_batch * world"
    steps = len(schedule) // gb
    log(f"run {run['name']}: {steps} steps, {gb} rows ({gb * seq:,} tokens) per step, accum {accum}, "
        f"urdu rows {n_urdu:,}, english rows {n_eng:,}, world {world}")

    # ---------------------------------------------------------------- model
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32,
                                                 attn_implementation="sdpa")
    if tk == "ext":
        model = extend_embeddings(model, data_dir, log)
    model.to(dev)
    if run["grad_ckpt"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    def make_opt(params, lr):
        groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": run["weight_decay"]},
                  {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
        if run["adam8bit"]:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    embed_steps = run["embed_warmup_steps"] if tk == "ext" else 0
    emb = model.get_input_embeddings().weight
    if embed_steps:
        for p in model.parameters():
            p.requires_grad_(False)
        emb.requires_grad_(True)
    def wrap(m):
        w = DDP(m, device_ids=[dev.index], find_unused_parameters=False) if ddp else m
        # compile after DDP wrapping (the supported order); about 1.7x faster on T4 in our benchmark
        return (torch.compile(w) if run["compile"] else w), w

    fwd, wrapped = wrap(model)
    opt = make_opt([p for p in model.parameters() if p.requires_grad],
                   run["embed_warmup_lr"] if embed_steps else run["peak_lr"])
    scaler = torch.amp.GradScaler("cuda")

    main_steps = steps - embed_steps
    warm = max(1, int(main_steps * run["warmup_frac"]))

    def lr_at(s):
        if s < embed_steps:
            return run["embed_warmup_lr"]
        s -= embed_steps
        if s < warm:
            return run["peak_lr"] * (s + 1) / warm
        p = (s - warm) / max(1, main_steps - warm)
        lo = run["peak_lr"] * run["min_lr_frac"]
        return lo + 0.5 * (run["peak_lr"] - lo) * (1 + math.cos(math.pi * p))

    def batch(rows_spec):
        x = np.stack([(urdu if lang == 0 else eng)[i] for lang, i in rows_spec]).astype(np.int64)
        return torch.from_numpy(x).to(dev, non_blocking=True)

    @torch.no_grad()
    def evaluate():
        # one row at a time: with a 160k vocabulary the logits of a 4 x 1,024 batch alone take 2.6 GB
        model.eval()
        torch.cuda.empty_cache()
        res = {}
        for name, rows, key in [("urdu", urdu_val, "urdu_val"), ("eng", eng_val, "eng_val")]:
            n = min(run["eval_rows"], len(rows))
            mine = list(range(rank, n, world))
            tot = torch.zeros((), device=dev)
            cnt = torch.zeros((), device=dev)
            for s in range(0, len(mine)):
                x = torch.from_numpy(np.stack([rows[i] for i in mine[s:s + 1]]).astype(np.int64)).to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=x, labels=x)
                k = x[:, 1:].numel()
                tot += out.loss.float() * k
                cnt += k
            if ddp:
                dist.all_reduce(tot)
                dist.all_reduce(cnt)
            loss = (tot / cnt).item()
            bpt = meta["streams"][f"{key}_{tk}"]["bytes_per_token"]
            res[name] = {"loss": round(loss, 4), "ppl": round(math.exp(loss), 3),
                         "bits_per_byte": round(loss / math.log(2) / bpt, 4)}
        model.train()
        torch.cuda.empty_cache()
        return res

    history = {"run": run, "train": [], "val": []}
    v = evaluate()
    history["val"].append({"step": 0, **v})
    log(f"step 0 val {v}")
    t0 = time.time()
    tokens_done = 0
    for step in range(steps):
        if embed_steps and step == embed_steps:
            for p in model.parameters():
                p.requires_grad_(True)
            opt = make_opt(list(model.parameters()), run["peak_lr"])
            fwd, wrapped = wrap(model)
            log(f"step {step}: embedding warm-up done, full fine-tuning from here")
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        spec = schedule[step * gb:(step + 1) * gb]
        mine = spec[rank::world]
        loss_sum = 0.0
        for a in range(accum):
            x = batch(mine[a * mb:(a + 1) * mb])
            ctx = wrapped.no_sync() if (ddp and a < accum - 1) else _null()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = fwd(input_ids=x, labels=x).loss / accum
                scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        tokens_done += gb * seq
        if master and (step % 10 == 0 or step == steps - 1):
            el = time.time() - t0
            history["train"].append({"step": step + 1, "loss": round(loss_sum, 4), "lr": lr,
                                     "grad_norm": round(float(gnorm), 3), "tokens": tokens_done,
                                     "tok_per_s": round(tokens_done / el)})
            log(f"step {step + 1}/{steps} loss {loss_sum:.4f} lr {lr:.2e} gnorm {float(gnorm):.2f} "
                f"{tokens_done / el:,.0f} tok/s, {el / 60:.1f} min")
        if (step + 1) % run["eval_every"] == 0 or step == steps - 1:
            v = evaluate()
            history["val"].append({"step": step + 1, **v})
            log(f"step {step + 1} val {v}")
            if master:
                json.dump(history, open(f"{out_dir}/history.json", "w"), indent=1)

    history["minutes"] = round((time.time() - t0) / 60, 1)
    if master:
        json.dump(history, open(f"{out_dir}/history.json", "w"), indent=1)
        if run["save"]:
            model.config.use_cache = True
            model.to(torch.bfloat16).save_pretrained(f"{out_dir}/model", safe_serialization=True)
            save_tokenizer(tk, data_dir, f"{out_dir}/model")
        log(f"done in {history['minutes']} min")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ext_tokenizer_path():
    return glob.glob("/kaggle/input/**/extended_5k_tokenizer.json", recursive=True)[0]


def extend_embeddings(model, data_dir, log):
    """Resize the tied embedding matrix to the extended vocabulary and initialise every row.

    Rows are matched by token string: a token that exists in Qwen's tokenizer copies its trained row
    (this covers all old BPE tokens and the special tokens, whose ids moved); a new token gets the
    mean of the rows of the Qwen pieces that spell the same bytes.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    old = Tokenizer.from_file(hf_hub_download("Qwen/Qwen2.5-0.5B", "tokenizer.json"))
    new = Tokenizer.from_file(ext_tokenizer_path())
    old_emb = model.get_input_embeddings().weight.data.clone()
    n_new = new.get_vocab_size()
    padded = ((n_new + 63) // 64) * 64
    model.resize_token_embeddings(padded, mean_resizing=False)
    emb = model.get_input_embeddings().weight.data
    old_vocab = old.get_vocab()
    copied = averaged = 0
    mean_row = old_emb[: old.get_vocab_size()].mean(0)
    for tok, nid in new.get_vocab().items():
        oid = old_vocab.get(tok)
        if oid is not None:
            emb[nid] = old_emb[oid]
            copied += 1
        else:
            text = new.decode([nid])
            pieces = old.encode(text, add_special_tokens=False).ids
            emb[nid] = old_emb[pieces].mean(0) if pieces else mean_row
            averaged += 1
    for nid in range(n_new, padded):
        emb[nid] = mean_row
    model.config.vocab_size = padded
    model.config.eos_token_id = new.token_to_id("<|endoftext|>")
    model.config.bos_token_id = None
    model.tie_weights()
    log(f"extended embeddings: {copied:,} rows copied, {averaged:,} new rows mean-initialised, padded to {padded:,}")
    return model


def save_tokenizer(tk, data_dir, path):
    """Save a Hugging Face tokenizer next to the model (original or extended)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    base = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if tk == "orig":
        base.save_pretrained(path)
        return
    # the extended tokenizer.json already marks <|im_start|>, <|im_end|> and the other Qwen specials as special
    fast = PreTrainedTokenizerFast(tokenizer_file=ext_tokenizer_path(), eos_token="<|endoftext|>",
                                   pad_token="<|endoftext|>")
    fast.chat_template = base.chat_template
    fast.save_pretrained(path)


if __name__ == "__main__":
    main()
