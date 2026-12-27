"""Merge evaluation outputs into demo/results.json for the demo's Results tab.

Reads results/eval/auto_metrics_*.json (perplexity, Belebele), results/eval/gen_metrics.json
(language fidelity, chrF) and eval/judge/summary.json (LLM judge) when it exists.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "S0_direct": "S0: direct SFT",
         "S1_cpt": "S1: CPT 20M + SFT", "S2_final": "S2: CPT 100M + SFT (ours)"}

auto = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "eval", "auto_metrics_*.json"))):
    auto.update(json.load(open(f)))
gen = json.load(open(os.path.join(ROOT, "results", "eval", "gen_metrics.json")))
jpath = os.path.join(ROOT, "eval", "judge", "summary.json")
judge = json.load(open(jpath))["pointwise"] if os.path.exists(jpath) else {}

out = {}
for key, label in NAMES.items():
    a, g, j = auto.get(key, {}), gen.get(key, {}), judge.get(key, {})
    out[label] = {"urdu_ppl": a.get("urdu_ppl"), "eng_ppl": a.get("eng_ppl"),
                  "belebele_ur": a.get("belebele_urd_Arab"), "belebele_en": a.get("belebele_eng_Latn"),
                  "fidelity_ur": g.get("language_fidelity_ur"),
                  "chrf_en2ur": g.get("chrf_translate_en2ur"), "chrf_ur2en": g.get("chrf_translate_ur2en"),
                  "judge_overall": j.get("overall")}
json.dump(out, open(os.path.join(ROOT, "demo", "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
