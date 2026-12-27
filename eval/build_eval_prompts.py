"""Assemble the 150-prompt judge set and check it against the SFT training data for contamination.

  90 hand-written prompts (prompts_handwritten.json)
  15 Urdu + 15 English summarization prompts from the XL-Sum test split (never used in SFT), with the
     human summary as reference
  15 English->Urdu + 15 Urdu->English translation prompts from Belebele passages (FLORES-200 text,
     aligned across languages), with the other language's passage as reference

Contamination check: every prompt is compared with every SFT training prompt by word 8-gram overlap;
the share of prompts with any shared 8-gram is reported (and printed if non-zero).

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import json
import os
import random
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "F:/LLM-Assignment1")
from normalize import normalize  # noqa: E402

SFT_DIR = sys.argv[1] if len(sys.argv) > 1 else "E:/pip_temp/claude/s/043899130557/scratchpad/sft_out"
random.seed(2026)
out = []

hand = json.load(open(os.path.join(HERE, "prompts_handwritten.json"), encoding="utf-8"))["prompts"]
for p in hand:
    out.append({**p, "prompt": normalize(p["prompt"]) if p["expected_lang"] == "ur" else p["prompt"]})


def xlsum(lang, n, template):
    rows = [json.loads(l) for l in open(os.path.join(SFT_DIR, f"xlsum_{lang}_test.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if 500 <= len(r["text"]) <= 2200]
    for i, r in enumerate(random.sample(rows, n)):
        code = "ur" if lang == "urdu" else "en"
        out.append({"id": f"sum_{code}_{i + 1:02d}", "category": f"summarize_{code}", "expected_lang": code,
                    "prompt": template.format(text=r["text"]), "reference": r["summary"], "source": r["url"]})


xlsum("urdu", 15, "درج ذیل خبر کا خلاصہ دو تین جملوں میں لکھیں:\n\n{text}")
xlsum("english", 15, "Summarize the following news article in two or three sentences:\n\n{text}")


def belebele(config):
    """All 900 rows of one Belebele language config, cached locally after the first download."""
    import time
    cache = os.path.join(HERE, "cache", f"belebele_{config}.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    rows, off = [], 0
    while off < 900:
        url = (f"https://datasets-server.huggingface.co/rows?dataset=facebook/belebele&config={config}"
               f"&split=test&offset={off}&length=100")
        for attempt in range(8):
            try:
                rows += [r["row"] for r in json.loads(urllib.request.urlopen(url, timeout=120).read())["rows"]]
                break
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(20 * (attempt + 1))
        off += 100
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(rows, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return rows


ur_rows, en_rows = belebele("urd_Arab"), belebele("eng_Latn")
en_by_link = {e["link"]: e["flores_passage"] for e in en_rows}
pairs, seen = [], set()
for u in ur_rows:  # the two configs list rows in different orders, so match passages by source link
    link = u["link"]
    if link in seen or link not in en_by_link:
        continue
    seen.add(link)
    if 200 <= len(en_by_link[link]) <= 700:
        pairs.append((normalize(u["flores_passage"]), en_by_link[link], link))
pairs.sort(key=lambda x: x[2])
random.shuffle(pairs)
for i, (ur, en, link) in enumerate(pairs[:15]):
    out.append({"id": f"tr_en2ur_{i + 1:02d}", "category": "translate_en2ur", "expected_lang": "ur",
                "prompt": f"Translate the following English text into Urdu:\n\n{en}", "reference": ur, "source": link})
for i, (ur, en, link) in enumerate(pairs[15:30]):
    out.append({"id": f"tr_ur2en_{i + 1:02d}", "category": "translate_ur2en", "expected_lang": "en",
                "prompt": f"درج ذیل اردو متن کا انگریزی میں ترجمہ کریں:\n\n{ur}", "reference": en, "source": link})

# ---------------------------------------------------------------- contamination check (word 8-grams)
# Instruction templates are shared with the SFT data on purpose, so they are removed before comparing;
# what matters is whether the content (question, article, passage) was seen in training.
TEMPLATES = ["درج ذیل خبر کا خلاصہ دو تین جملوں میں لکھیں:", "Summarize the following news article in two or three sentences:",
             "Translate the following English text into Urdu:", "درج ذیل اردو متن کا انگریزی میں ترجمہ کریں:"]


def grams(s, n=8):
    w = s.split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def body(text):
    for t in TEMPLATES:
        text = text.replace(t, " ")
    return text


train_grams = {}
for line in open(os.path.join(SFT_DIR, "sft_train.jsonl"), encoding="utf-8"):
    m = json.loads(line)["messages"]
    for g in grams(body(m[1]["content"])) | grams(m[2]["content"]):
        train_grams.setdefault(g, m[1]["content"][:120])
report = []
for p in out:
    g = grams(body(p["prompt"]))
    shared = [x for x in g if x in train_grams]
    if shared:
        report.append({"id": p["id"], "shared_8grams": len(shared), "prompt_8grams": len(g),
                       "overlap": round(len(shared) / max(1, len(g)), 3), "example_train_prompt": train_grams[shared[0]]})
contaminated = [r for r in report if r["overlap"] >= 0.2]
print(f"{len(out)} prompts; {len(report)} share any 8-gram, {len(contaminated)} overlap >= 20%")
for r in report:
    print("  ", r)
hits = [r["id"] for r in contaminated]

with open(os.path.join(HERE, "prompts_eval.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    for p in out:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
from collections import Counter  # noqa: E402
print(Counter(p["category"] for p in out))
json.dump({"prompts": len(out), "contaminated_overlap_ge_20pct": hits, "any_shared_8gram": report}, open(os.path.join(HERE, "contamination.json"), "w"), indent=1)
