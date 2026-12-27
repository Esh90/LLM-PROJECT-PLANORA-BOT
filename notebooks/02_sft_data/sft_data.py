# Stage 1b: bilingual instruction dataset for supervised fine-tuning (runs on Kaggle CPU).
#
# Sources (all open):
#   Urdu    large-traversaal/urdu-instruct (CC BY-SA 4.0): QA, reasoning, translation, generation,
#           classification, sentiment, ethics. Ethics (mostly refusals) is capped so the model does not
#           learn to refuse ordinary requests; translation is capped so it does not dominate.
#           CohereLabs/aya_dataset, Urdu subset (Apache 2.0): human-written, all kept.
#           XL-Sum Urdu (BBC Urdu, CC BY-NC-SA 4.0): article -> summary, train split only.
#   English yahma/alpaca-cleaned (CC BY 4.0), databricks/databricks-dolly-15k (CC BY-SA 3.0),
#           XL-Sum English (BBC, CC BY-NC-SA 4.0): train split only.
# Processing: Urdu text goes through our Assignment 1 normalize() (same conventions as the CPT corpus),
# empty and very short replies are dropped, Urdu replies must be mostly Urdu script (except
# translations into English), exact duplicate prompts are removed, and 2% is held out for validation.
# Every example is a ChatML conversation with one fixed bilingual system prompt.
#
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile

import regex

ASSETS = os.path.dirname(glob.glob("/kaggle/input/**/a1_checksums.txt", recursive=True)[0])
sys.path.insert(0, ASSETS)
from normalize import normalize  # noqa: E402

from datasets import load_dataset  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

OUT = "/kaggle/working"
SYSTEM = "You are a helpful bilingual assistant. Answer in the same language as the user: Urdu or English."
random.seed(1337)
ARABIC = regex.compile(r"[\p{Script=Arabic}&&\p{L}]", flags=regex.V1)
LETTER = regex.compile(r"\p{L}")
stats = {}


def urdu_ratio(s):
    letters = len(LETTER.findall(s))
    return len(ARABIC.findall(s)) / letters if letters else 0.0


def conv(user, assistant, lang, source, task):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user.strip()},
                         {"role": "assistant", "content": assistant.strip()}],
            "lang": lang, "source": source, "task": task}


examples = []

# ------------------------------------------------------------------ urdu-instruct
ui = load_dataset("large-traversaal/urdu-instruct", split="train")
caps = {"ethics": 2500, "translation": 6000}
by_cat = {}
for r in ui:
    by_cat.setdefault(r["category"], []).append(r)
kept = 0
for cat, rows in by_cat.items():
    random.shuffle(rows)
    rows = rows[: caps.get(cat, len(rows))]
    for r in rows:
        ins, out = normalize(r["instruction"] or ""), normalize(r["output"] or "")
        if len(ins) < 5 or len(out) < 2:
            continue
        to_english = cat == "translation" and urdu_ratio(out) < 0.3
        if not to_english and urdu_ratio(out) < 0.5:
            continue  # Urdu prompt answered mostly in another script
        lang = "ur" if urdu_ratio(ins) >= 0.5 else "en"
        examples.append(conv(ins, out, lang, "urdu-instruct", cat))
        kept += 1
stats["urdu-instruct"] = {"rows": len(ui), "kept": kept, "categories": {c: len(v) for c, v in by_cat.items()}}

# ------------------------------------------------------------------ Aya (Urdu, human-written)
aya = load_dataset("CohereLabs/aya_dataset", split="train").filter(lambda r: r["language"] == "Urdu")
for r in aya:
    ins, out = normalize(r["inputs"]), normalize(r["targets"])
    if len(ins) >= 5 and len(out) >= 2:
        examples.append(conv(ins, out, "ur", "aya", "aya"))
stats["aya_urdu"] = len(aya)


# ------------------------------------------------------------------ XL-Sum (summarization)
def xlsum(lang_name, n, templates, norm):
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{lang_name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    rows = {}
    with tarfile.open(path, "r:bz2") as tf:
        for m in tf.getmembers():
            for split in ["train", "test"]:
                if m.name.endswith(f"_{split}.jsonl"):
                    rows[split] = [json.loads(l) for l in tf.extractfile(m).read().decode("utf-8").splitlines()]
    train = rows["train"]
    random.shuffle(train)
    out = []
    for r in train:
        text = norm(r["text"])
        if len(text) < 300:
            continue
        text = text[:1800]
        cut = max(text.rfind("\u06d4"), text.rfind(". "))
        text = text[: cut + 1] if cut > 600 else text
        out.append(conv(random.choice(templates).format(text=text), norm(r["summary"]),
                        "ur" if lang_name == "urdu" else "en", f"xlsum-{lang_name}", "summarization"))
        if len(out) >= n:
            break
    # keep the official test split for evaluation prompts
    with open(f"{OUT}/xlsum_{lang_name}_test.jsonl", "w", encoding="utf-8") as f:
        for r in rows["test"][:300]:
            f.write(json.dumps({"text": norm(r["text"]), "summary": norm(r["summary"]), "title": norm(r["title"]),
                                "url": r["url"]}, ensure_ascii=False) + "\n")
    return out


UR_SUM = ["درج ذیل خبر کا خلاصہ دو تین جملوں میں لکھیں:\n\n{text}",
          "اس مضمون کا مختصر خلاصہ بیان کریں:\n\n{text}",
          "{text}\n\nاوپر دی گئی تحریر کا ایک مختصر خلاصہ لکھیں۔"]
EN_SUM = ["Summarize the following news article in two or three sentences:\n\n{text}",
          "Write a short summary of this article:\n\n{text}",
          "{text}\n\nSummarize the text above briefly."]
ur_sum = xlsum("urdu", 4000, UR_SUM, normalize)
en_sum = xlsum("english", 2000, EN_SUM, lambda s: " ".join(s.split()))
examples += ur_sum + en_sum
stats["xlsum"] = {"urdu": len(ur_sum), "english": len(en_sum)}

# ------------------------------------------------------------------ English instructions
alp = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=1337)
n = 0
for r in alp:
    user = r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "")
    if len(r["output"]) < 2 or urdu_ratio(user) > 0.1:
        continue
    examples.append(conv(user, r["output"], "en", "alpaca-cleaned", "general"))
    n += 1
    if n >= 10000:
        break
dolly = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=1337)
m = 0
for r in dolly:
    user = r["instruction"] + (("\n\n" + r["context"]) if r["context"] else "")
    if len(user) > 3000 or len(r["response"]) < 2:
        continue
    examples.append(conv(user, r["response"], "en", "dolly", r["category"]))
    m += 1
    if m >= 3000:
        break
stats["english"] = {"alpaca": n, "dolly": m}

# ------------------------------------------------------------------ dedup, split, save
seen, final = set(), []
for e in examples:
    key = hashlib.blake2b(" ".join(e["messages"][1]["content"].split()).lower().encode(), digest_size=12).digest()
    if key in seen:
        continue
    seen.add(key)
    final.append(e)
stats["duplicates_removed"] = len(examples) - len(final)
random.shuffle(final)
n_val = int(len(final) * 0.02)
val, train = final[:n_val], final[n_val:]
for name, rows in [("sft_train", train), ("sft_val", val)]:
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

from collections import Counter  # noqa: E402

stats["train_size"] = len(train)
stats["val_size"] = len(val)
stats["by_lang"] = dict(Counter(e["lang"] for e in train))
stats["by_source"] = dict(Counter(e["source"] for e in train))
stats["by_task"] = dict(Counter(e["task"] for e in train).most_common())

# token counts under both tokenizers (assistant tokens are what the loss is computed on)
from tokenizers import Tokenizer  # noqa: E402

for tname, path in [("orig", hf_hub_download("Qwen/Qwen2.5-0.5B", "tokenizer.json")),
                    ("ext", f"{ASSETS}/extended_5k_tokenizer.json")]:
    tok = Tokenizer.from_file(path)
    total = assistant = 0
    for e in train:
        for msg in e["messages"]:
            k = len(tok.encode(msg["content"], add_special_tokens=False).ids) + 5
            total += k
            if msg["role"] == "assistant":
                assistant += k
    stats[f"tokens_{tname}"] = {"total": total, "assistant": assistant}
json.dump(stats, open(f"{OUT}/sft_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1, ensure_ascii=False))
