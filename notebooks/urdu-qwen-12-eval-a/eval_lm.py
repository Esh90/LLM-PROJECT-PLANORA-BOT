# Stage 4: automatic evaluation of every checkpoint (runs on one Kaggle T4).
#
# For each model:
#   1. Perplexity and bits per byte on held-out Urdu (Assignment 1 test split, never trained on) and
#      held-out English (FineWeb-Edu documents not in the replay buffer). Text is cut into
#      non-overlapping 1,024-token windows. Perplexity is per token of the model's own tokenizer, so
#      it is only comparable between models that share a tokenizer; bits per byte divides the total
#      negative log-likelihood by the UTF-8 byte count, which is comparable across tokenizers.
#   2. Belebele (urd_Arab, eng_Latn; 900 questions each): for each question we score the four
#      answer options by the log-likelihood of the option text after the passage and question,
#      normalised by option length in bytes, and pick the highest (zero-shot).
#   3. Generations for the 150 judge prompts, in ChatML with the same system prompt used in SFT.
#      Greedy decoding, max 384 new tokens, repetition penalty 1.1, the same for every model.
#      Tokens per second and output tokens per character are recorded (tokenizer efficiency).
#
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import argparse
import glob
import json
import math
import os
import time

# defaults used when the script runs without arguments (filled in by make_kernel.py)
DEFAULT_ARGS = {'models': {'base': 'Qwen/Qwen2.5-0.5B', 'instruct': 'Qwen/Qwen2.5-0.5B-Instruct', 'S0_direct': 'S0_direct', 'S1_cpt': 'S1_cpt', 'A1_u100': 'A1_u100@ppl+belebele', 'A2_u90': 'A2_u90@ppl+belebele', 'A3_u75': 'A3_u75@ppl+belebele', 'A4_u50': 'A4_u50@ppl+belebele', 'V1_ext_u75': 'V1_ext_u75@ppl+belebele'}, 'tasks': 'ppl,belebele,generate'}
SYSTEM = "You are a helpful bilingual assistant. Answer in the same language as the user: Urdu or English."


def find_one(pattern):
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def resolve(spec):
    if spec.startswith("Qwen/"):
        return spec
    return os.path.dirname(find_one(f"/kaggle/input/**/{spec}/model/config.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=json.dumps(DEFAULT_ARGS.get("models", {})),
                    help='JSON dict name -> "Qwen/..." or CPT/SFT run name')
    ap.add_argument("--tasks", default=DEFAULT_ARGS.get("tasks", "ppl,belebele,generate"))
    ap.add_argument("--ppl-bytes", type=int, default=1_500_000)
    ap.add_argument("--max-new", type=int, default=384)
    args = ap.parse_args()
    models = json.loads(args.models)
    tasks = args.tasks.split(",")
    # a model spec may carry its own task list: "S0_direct@ppl+generate"
    for v in models.values():
        if "@" in v:
            tasks = sorted(set(tasks) | set(v.split("@")[1].split("+")))

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda")
    out_dir = "/kaggle/working/eval"
    os.makedirs(out_dir, exist_ok=True)

    def read_jsonl(pattern):
        return [json.loads(l) for l in open(find_one(pattern), encoding="utf-8")]

    texts = {}
    if "ppl" in tasks:
        for lang, pat in [("urdu", "/kaggle/input/**/eval/urdu_test.jsonl"), ("eng", "/kaggle/input/**/eval/eng_test.jsonl")]:
            docs, size = [], 0
            for r in read_jsonl(pat):
                docs.append(r["text"])
                size += len(r["text"].encode())
                if size >= args.ppl_bytes:
                    break
            texts[lang] = docs
    bele = {}
    if "belebele" in tasks:
        for lang in ["urd_Arab", "eng_Latn"]:
            bele[lang] = load_dataset("facebook/belebele", lang, split="test")
    prompts = read_jsonl("/kaggle/input/**/prompts_eval.jsonl") if "generate" in tasks else []

    results = {}
    for name, spec in models.items():
        spec, _, mt = spec.partition("@")
        mtasks = mt.split("+") if mt else tasks
        path = resolve(spec)
        print(f"=== {name}: {path}", flush=True)
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = "<|endoftext|>"
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
        res = {"path": path, "vocab": len(tok)}

        if "ppl" in mtasks:
            for lang, docs in texts.items():
                eos = tok.convert_tokens_to_ids("<|endoftext|>")
                stream = []
                for d in docs:
                    stream += tok.encode(d, add_special_tokens=False) + [eos]
                nbytes = sum(len(d.encode()) for d in docs)
                nll, ntok = 0.0, 0
                with torch.no_grad():
                    for s in range(0, len(stream) - 1, 1024 * 8):
                        chunk = stream[s:s + 1024 * 8 + 1]
                        rows = [chunk[i:i + 1025] for i in range(0, len(chunk) - 1, 1024)]
                        rows = [r for r in rows if len(r) > 1]
                        for r in rows:
                            x = torch.tensor([r], device=dev)
                            logits = model(input_ids=x[:, :-1]).logits.float()
                            nll += torch.nn.functional.cross_entropy(logits[0], x[0, 1:], reduction="sum").item()
                            ntok += x.size(1) - 1
                res[f"{lang}_ppl"] = round(math.exp(nll / ntok), 3)
                res[f"{lang}_bpb"] = round(nll / math.log(2) / nbytes, 4)
                res[f"{lang}_tokens"] = ntok
                res[f"{lang}_bytes_per_token"] = round(nbytes / ntok, 3)
                print(name, lang, res[f"{lang}_ppl"], res[f"{lang}_bpb"], flush=True)

        if "belebele" in mtasks:
            for lang, ds in bele.items():
                q_word, a_word = ("سوال", "جواب") if lang == "urd_Arab" else ("Question", "Answer")
                correct = 0
                with torch.no_grad():
                    for r in ds:
                        ctx = f"{r['flores_passage']}\n{q_word}: {r['question']}\n{a_word}:"
                        ctx_ids = tok.encode(ctx, add_special_tokens=False)
                        scores = []
                        for k in range(1, 5):
                            opt = " " + r[f"mc_answer{k}"]
                            opt_ids = tok.encode(opt, add_special_tokens=False)
                            x = torch.tensor([ctx_ids + opt_ids], device=dev)
                            logp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
                            tgt = x[0, len(ctx_ids):]
                            lp = logp[len(ctx_ids) - 1:].gather(1, tgt[:, None]).sum().item()
                            scores.append(lp / max(1, len(opt.encode())))
                        correct += int(max(range(4), key=lambda i: scores[i]) + 1 == int(r["correct_answer_num"]))
                res[f"belebele_{lang}"] = round(correct / len(ds), 4)
                print(name, lang, res[f"belebele_{lang}"], flush=True)

        if "generate" in mtasks:
            gens = []
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            eos_ids = [im_end, tok.convert_tokens_to_ids("<|endoftext|>")]
            t0, n_new = time.time(), 0
            for s in range(0, len(prompts), 8):
                batch = prompts[s:s + 8]
                texts_in = [f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{p['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                            for p in batch]
                enc = tok(texts_in, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, repetition_penalty=1.1,
                                         eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
                for p, row in zip(batch, out[:, enc["input_ids"].shape[1]:]):
                    ids = [t for t in row.tolist() if t not in eos_ids and t != tok.pad_token_id]
                    text = tok.decode(ids, skip_special_tokens=True).strip()
                    n_new += len(ids)
                    gens.append({"id": p["id"], "category": p["category"], "expected_lang": p["expected_lang"],
                                 "output": text, "new_tokens": len(ids), "chars": len(text)})
            el = time.time() - t0
            res["gen_tokens_per_sec"] = round(n_new / el, 1)
            ur = [g for g in gens if g["expected_lang"] == "ur" and g["chars"]]
            res["urdu_output_tokens_per_char"] = round(sum(g["new_tokens"] for g in ur) / max(1, sum(g["chars"] for g in ur)), 4)
            with open(f"{out_dir}/gen_{name}.jsonl", "w", encoding="utf-8") as f:
                for g in gens:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
        results[name] = res
        json.dump(results, open(f"{out_dir}/auto_metrics.json", "w"), indent=1)
        del model
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
