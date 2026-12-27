"""Automatic metrics on the generations for the 150 judge prompts (no LLM involved).

  chrF (sacrebleu) against the human reference, for translation and summarization prompts
  language fidelity  share of replies written in the expected language (Arabic-script letter ratio:
                     >= 0.5 counts as Urdu, < 0.2 as English; English terms inside Urdu are allowed)
  repetition rate    share of replies that contain the same 4-gram 4 or more times (degenerate loops)
  empty rate, mean reply length in words

Usage: python analysis/gen_metrics.py results/eval eval/prompts_eval.jsonl
Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import glob
import json
import os
import sys
from collections import Counter

import regex
import sacrebleu

ARABIC = regex.compile(r"[\p{Script=Arabic}&&\p{L}]", flags=regex.V1)
LETTER = regex.compile(r"\p{L}")


def urdu_ratio(s):
    letters = len(LETTER.findall(s))
    return len(ARABIC.findall(s)) / letters if letters else 0.0


def lang_ok(text, expected):
    r = urdu_ratio(text)
    return r >= 0.5 if expected == "ur" else r < 0.2


def loops(text):
    w = text.split()
    grams = Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
    return bool(grams) and max(grams.values()) >= 4


def main():
    gen_dir, prompts_path = sys.argv[1], sys.argv[2]
    prompts = {p["id"]: p for p in map(json.loads, open(prompts_path, encoding="utf-8"))}
    out = {}
    for f in sorted(glob.glob(os.path.join(gen_dir, "gen_*.jsonl"))):
        name = os.path.basename(f)[4:-6]
        gens = [json.loads(l) for l in open(f, encoding="utf-8")]
        res = {"n": len(gens)}
        res["language_fidelity"] = round(sum(lang_ok(g["output"], g["expected_lang"]) for g in gens) / len(gens), 3)
        for lang in ["ur", "en"]:
            sub = [g for g in gens if g["expected_lang"] == lang]
            res[f"language_fidelity_{lang}"] = round(sum(lang_ok(g["output"], lang) for g in sub) / max(1, len(sub)), 3)
        res["repetition_rate"] = round(sum(loops(g["output"]) for g in gens) / len(gens), 3)
        res["empty_rate"] = round(sum(not g["output"].strip() for g in gens) / len(gens), 3)
        res["mean_words"] = round(sum(len(g["output"].split()) for g in gens) / len(gens), 1)
        for cat in ["translate_en2ur", "translate_ur2en", "summarize_ur", "summarize_en"]:
            sub = [g for g in gens if g["category"] == cat]
            if sub:
                hyp = [g["output"] for g in sub]
                ref = [prompts[g["id"]]["reference"] for g in sub]
                res[f"chrf_{cat}"] = round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2)
        out[name] = res
        print(name, res)
    json.dump(out, open(os.path.join(gen_dir, "gen_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
