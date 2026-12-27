# Kaggle T4 throughput benchmark v4 (v3 found torch.compile 1.7x faster; v4 sizes batch and checkpointing with compile) for full fine-tuning of Qwen2.5-0.5B.
# v2 result: plain fp16 AMP with gradient checkpointing gives ~1,800 tokens/s per GPU at batch 2 x 1024;
# Liger's fused cross-entropy was slower on T4 and did not reduce the loss, so it is dropped.
# This version tests memory savers that allow bigger batches or no recomputation:
# 8-bit AdamW (bitsandbytes), gradient checkpointing off, and torch.compile.
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import gc
import json
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)

import torch
from transformers import AutoModelForCausalLM

NAME = "Qwen/Qwen2.5-0.5B"
results = []


def bench(seq, bs, ckpt, opt8, compile_=False, steps=12):
    model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    if ckpt:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    if opt8:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=2e-5)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
    fwd = torch.compile(model) if compile_ else model
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    ids = torch.randint(0, 150000, (bs, seq), device="cuda")
    times, losses = [], []
    r = {"seq": seq, "batch": bs, "ckpt": ckpt, "adam8bit": opt8, "compile": compile_}
    try:
        for _ in range(steps):
            torch.cuda.synchronize()
            s = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = fwd(input_ids=ids, labels=ids).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - s)
            losses.append(loss.item())
        tps = seq * bs / (sum(times[4:]) / len(times[4:]))
        r.update({"tokens_per_sec_1gpu": round(tps), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "first_loss": round(losses[0], 3), "last_loss": round(losses[-1], 3)})
    except torch.OutOfMemoryError:
        r["result"] = "out of memory"
    except Exception as e:
        r["result"] = f"error: {type(e).__name__}: {str(e)[:200]}"
    del model, opt, fwd
    gc.collect()
    torch.cuda.empty_cache()
    print(r, flush=True)
    results.append(r)


bench(1024, 4, ckpt=True, opt8=True, compile_=True)    # v3 winner, for comparison
bench(1024, 8, ckpt=True, opt8=True, compile_=True)
bench(1024, 2, ckpt=False, opt8=True, compile_=True)
bench(1024, 4, ckpt=False, opt8=True, compile_=True)
json.dump(results, open("/kaggle/working/bench.json", "w"), indent=1)
print(json.dumps(results, indent=1))
