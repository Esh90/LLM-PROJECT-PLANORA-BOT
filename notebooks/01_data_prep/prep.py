# Stage 1: data curation for continual pre-training (runs on Kaggle CPU, no GPU quota).
#
#  1. Download the Assignment 1 Urdu corpus (train/val/test) from our public Drive folder and verify
#     each file against its SHA-256 checksum.
#  2. Audit and re-clean the Urdu text: HTML tags and entities, U+FFFD, control characters, non-NFC
#     text, exact duplicate documents. Assignment 1 already cleaned it; this pass verifies that and
#     removes anything left, with counts written to prep_report.json.
#  3. English replay data: FineWeb-Edu (sample-10BT), streamed.
#  4. Tokenise Urdu and English with both tokenizers (original Qwen2.5 and our extended one) and
#     write flat uint32 token streams with <|endoftext|> after every document. Training packs them
#     into 1,024-token rows and mixes languages at a chosen ratio.
#  5. Held-out evaluation text: Urdu from Assignment 1 test.txt, English from separate FineWeb-Edu docs.
#
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import unicodedata

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)

import gdown
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

OUT = "/kaggle/working"
import glob

# the dataset mount path differs between Kaggle versions, so find our assets by file name
ASSETS = os.path.dirname(glob.glob("/kaggle/input/**/a1_checksums.txt", recursive=True)[0])
print("assets at", ASSETS, os.listdir(ASSETS), flush=True)
RAW = "/tmp/raw"
os.makedirs(RAW, exist_ok=True)
os.makedirs(f"{OUT}/eval", exist_ok=True)
EOT = "<|endoftext|>"
report = {}
t0 = time.time()

# ------------------------------------------------------------------ 1. download and verify
DRIVE = {"train.txt": "15l3G65wg1sVXmBHRxZWEPSiBkM6zmU4X", "val.txt": "1rxrrTyq0uzrTGhp1IUZwujflxVJQtNGO",
         "test.txt": "1q7tF9hJXKWpv-3g87h0XFIYboVuVB5aA"}
expected = {}
for line in open(f"{ASSETS}/a1_checksums.txt"):
    digest, name = line.split()
    expected[name] = digest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


for name, fid in DRIVE.items():
    path = f"{RAW}/{name}"
    for attempt in range(5):
        gdown.download(id=fid, output=path, quiet=True)
        if os.path.exists(path) and sha256(path) == expected[name]:
            break
        print(f"{name}: checksum mismatch or failed download, retrying", flush=True)
    else:
        raise SystemExit(f"could not download {name}")
    print(f"{name}: {os.path.getsize(path):,} bytes, checksum OK", flush=True)


def read_docs(path):
    with open(path, encoding="utf-8") as f:
        return [d for d in f.read().split(EOT) if d.strip()]


# ------------------------------------------------------------------ 2. audit and re-clean
TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^<>]{0,200})?/?>")
ENTITY = re.compile(r"&(#\d{1,6}|#x[0-9a-fA-F]{1,6}|[a-zA-Z]{2,8});")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")


def audit_and_clean(docs, name):
    stats = {"docs_in": len(docs), "docs_with_html_tag": 0, "docs_with_entity": 0, "docs_with_control_or_fffd": 0,
             "docs_not_nfc": 0, "exact_duplicates": 0, "short_after_clean": 0, "docs_out": 0}
    seen, out = set(), []
    for d in docs:
        if TAG.search(d):
            stats["docs_with_html_tag"] += 1
            d = TAG.sub(" ", d)
        if ENTITY.search(d):
            stats["docs_with_entity"] += 1
            d = html.unescape(d)
        if CONTROL.search(d):
            stats["docs_with_control_or_fffd"] += 1
            d = CONTROL.sub("", d)
        if not unicodedata.is_normalized("NFC", d):
            stats["docs_not_nfc"] += 1
            d = unicodedata.normalize("NFC", d)
        d = re.sub(r"[ \t]{2,}", " ", d).strip()
        h = hashlib.blake2b(d.encode(), digest_size=12).digest()
        if h in seen:
            stats["exact_duplicates"] += 1
            continue
        if len(d) < 200:
            stats["short_after_clean"] += 1
            continue
        seen.add(h)
        out.append(d)
    stats["docs_out"] = len(out)
    stats["bytes_out"] = sum(len(d.encode()) for d in out)
    print(name, stats, flush=True)
    return out, seen


urdu = {}
seen_all = set()
for split in ["train", "val", "test"]:
    docs, seen = audit_and_clean(read_docs(f"{RAW}/{split}.txt"), f"urdu_{split}")
    if split != "train":  # guard against leakage: drop held-out docs that also occur in train
        before = len(docs)
        docs = [d for d in docs if hashlib.blake2b(d.encode(), digest_size=12).digest() not in seen_all]
        report[f"urdu_{split}_overlap_with_train_removed"] = before - len(docs)
    seen_all |= seen
    urdu[split] = docs
    report[f"urdu_{split}"] = {"docs": len(docs), "bytes": sum(len(d.encode()) for d in docs)}

# ------------------------------------------------------------------ 3. English replay (FineWeb-Edu)
from datasets import load_dataset

ENG_TRAIN_BYTES = 230_000_000  # about 50M Qwen tokens, enough for every planned run
ENG_EVAL_DOCS = 2000
stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
eng_eval, eng_train, size = [], [], 0
for i, row in enumerate(stream):
    text = unicodedata.normalize("NFC", row["text"]).strip()
    if len(text) < 200:
        continue
    if len(eng_eval) < ENG_EVAL_DOCS:
        eng_eval.append(text)
        continue
    eng_train.append(text)
    size += len(text.encode())
    if size >= ENG_TRAIN_BYTES:
        break
report["english_train"] = {"docs": len(eng_train), "bytes": size, "source": "HuggingFaceFW/fineweb-edu sample-10BT"}
report["english_eval"] = {"docs": len(eng_eval), "bytes": sum(len(d.encode()) for d in eng_eval)}
print("english", report["english_train"], flush=True)

# ------------------------------------------------------------------ 4. tokenise with both tokenizers
qwen_json = hf_hub_download("Qwen/Qwen2.5-0.5B", "tokenizer.json")
tokenizers = {"orig": Tokenizer.from_file(qwen_json), "ext": Tokenizer.from_file(f"{ASSETS}/extended_5k_tokenizer.json")}


def write_stream(tok, docs, path, batch=2000):
    eos = tok.token_to_id(EOT)
    n = 0
    with open(path, "wb") as f:
        for s in range(0, len(docs), batch):
            encs = tok.encode_batch(docs[s:s + batch], add_special_tokens=False)
            arr = np.concatenate([np.asarray(e.ids + [eos], dtype=np.uint32) for e in encs])
            arr.tofile(f)
            n += len(arr)
    return n, eos


meta = {"seq_len": 1024, "streams": {}}
for tname, tok in tokenizers.items():
    for lang, docs in [("urdu_train", urdu["train"]), ("urdu_val", urdu["val"]), ("eng_train", eng_train),
                       ("eng_val", eng_eval[:1000])]:
        path = f"{OUT}/{lang}_{tname}.bin"
        n, eos = write_stream(tok, docs, path)
        b = sum(len(d.encode()) for d in docs)
        meta["streams"][f"{lang}_{tname}"] = {"tokens": n, "bytes": b, "bytes_per_token": round(b / n, 3), "eos_id": eos}
        print(f"{lang}_{tname}: {n:,} tokens, {b / n:.2f} bytes/token", flush=True)
    meta[f"vocab_size_{tname}"] = tok.get_vocab_size()

# ------------------------------------------------------------------ 5. held-out evaluation text
with open(f"{OUT}/eval/urdu_test.jsonl", "w", encoding="utf-8") as f:
    for d in urdu["test"]:
        f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
with open(f"{OUT}/eval/eng_test.jsonl", "w", encoding="utf-8") as f:
    for d in eng_eval[1000:]:
        f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

report["seconds"] = round(time.time() - t0)
json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
json.dump(report, open(f"{OUT}/prep_report.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
print(json.dumps(report, indent=1))
