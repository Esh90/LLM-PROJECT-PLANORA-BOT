"""Vector figures for the LaTeX report, drawn straight from the run histories and evaluation outputs.

  python report/latex/make_figures.py        ->  report/latex/figures/*.pdf (+ .png previews)

Inputs: results/cpt/*/history.json, results/sft/*/history.json, results/eval/auto_metrics_*.json,
eval/judge/summary.json, eval/judge/verdicts.jsonl, eval/prompts_eval.jsonl, tokenizer_ext/compression_curve.json
"""
import glob
import json
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
INK, GREY = "#1f2430", "#9aa0a6"
MIX = {"A1_u100": "#08306b", "A2_u90": "#2171b5", "A3_u75": "#6baed6", "A4_u50": "#bdd7e7", "V1_ext_u75": "#e6550d"}
MIX_LABEL = {"A1_u100": "100% Urdu", "A2_u90": "90% Urdu", "A3_u75": "75% Urdu", "A4_u50": "50% Urdu",
             "V1_ext_u75": "75% Urdu, extended vocab."}
MODEL = {"base": ("Qwen base", "#c7cbd1"), "instruct": ("Qwen Instruct", "#f2a541"), "S0_direct": ("S0 direct SFT", "#9ecae1"),
         "S1_cpt": ("S1 CPT 20M+SFT", "#4292c6"), "S2_final": ("S2 PlanoraBot", "#08306b")}


def load(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def jsonl(p):
    return [json.loads(l) for l in open(os.path.join(ROOT, p), encoding="utf-8") if l.strip()]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


cpt = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results/cpt/*/history.json"))}
sft = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results/sft/*/history.json"))}
auto = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results/eval/auto_metrics_*.json"))):
    auto.update(json.load(open(f)))


def tokens_m(h, step):
    return step * h["run"]["global_batch_rows"] * h["run"]["seq_len"] / 1e6


# ---------------------------------------------------------------- Figure: CPT data mixture (Q1)
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.05]})
for r in ["A1_u100", "A2_u90", "A3_u75", "A4_u50", "V1_ext_u75"]:
    h = cpt[r]
    x = [tokens_m(h, p["step"]) for p in h["val"]]
    ls = "--" if r.startswith("V1") else "-"
    ax[0].plot(x, [p["urdu"]["bits_per_byte"] for p in h["val"]], ls, color=MIX[r], lw=1.4, label=MIX_LABEL[r])
    ax[1].plot(x, [p["eng"]["bits_per_byte"] for p in h["val"]], ls, color=MIX[r], lw=1.4)
ax[0].set(title="(a) Held-out Urdu", xlabel="CPT tokens (M)", ylabel="bits per byte (lower is better)", ylim=(0.78, 1.5))
ax[1].set(title="(b) Held-out English", xlabel="CPT tokens (M)", ylabel="bits per byte")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), handlelength=2)
for r in ["A1_u100", "A2_u90", "A3_u75", "A4_u50"]:
    u, e = auto[r]["urdu_bpb"], auto[r]["eng_bpb"]
    ax[2].scatter(u, e, s=30, color=MIX[r], edgecolor=INK, linewidth=0.5, zorder=3)
    ax[2].annotate(MIX_LABEL[r], (u, e), xytext=(5, -2 if r != "A1_u100" else -9), textcoords="offset points", fontsize=6.4)
pts = [(auto[r]["urdu_bpb"], auto[r]["eng_bpb"]) for r in ["A4_u50", "A3_u75", "A2_u90", "A1_u100"]]
ax[2].plot(*zip(*pts), color=GREY, lw=0.8, zorder=1)
ax[2].scatter(auto["V1_ext_u75"]["urdu_bpb"], auto["V1_ext_u75"]["eng_bpb"], marker="D", s=24, color=MIX["V1_ext_u75"], zorder=3)
ax[2].annotate("ext. vocab.", (auto["V1_ext_u75"]["urdu_bpb"], auto["V1_ext_u75"]["eng_bpb"]), xytext=(-4, 5),
               textcoords="offset points", fontsize=6.4, ha="right")
ax[2].scatter(auto["M_main"]["urdu_bpb"], auto["M_main"]["eng_bpb"], marker="*", s=70, color=INK, zorder=3)
ax[2].annotate("main CPT\n75%, 100M", (auto["M_main"]["urdu_bpb"], auto["M_main"]["eng_bpb"]), xytext=(5, 3),
               textcoords="offset points", fontsize=6.4)
ax[2].set(title="(c) Test-set trade-off", xlabel="Urdu bits per byte", ylabel="English bits per byte", xlim=(0.75, 1.05))
ax[2].annotate("", xy=(0.79, 0.93), xytext=(0.86, 1.21),
               arrowprops=dict(arrowstyle="-", color="none"))
fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
save(fig, "fig_cpt_mix")

# ---------------------------------------------------------------- Figure: main CPT + SFT curves
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.05))
h = cpt["M_main"]
x = [tokens_m(h, p["step"]) for p in h["val"]]
ax[0].plot(x, [p["urdu"]["bits_per_byte"] for p in h["val"]], "-o", ms=2.5, color=MODEL["S2_final"][1], lw=1.4, label="Urdu")
ax[0].plot(x, [p["eng"]["bits_per_byte"] for p in h["val"]], "-o", ms=2.5, color=MODEL["instruct"][1], lw=1.4, label="English")
ax[0].set(title="(a) Main CPT, 100M tokens", xlabel="CPT tokens (M)", ylabel="validation bits per byte")
ax[0].legend()
for k in ["S0_direct", "S1_cpt", "S2_final"]:
    v = sft[k]["val"]
    ax[1].plot([p["step"] for p in v], [p["ur"] for p in v], color=MODEL[k][1], lw=1.4, label=MODEL[k][0])
    ax[2].plot([p["step"] for p in v], [p["en"] for p in v], color=MODEL[k][1], lw=1.4)
ax[1].set(title="(b) SFT validation loss, Urdu", xlabel="SFT step", ylabel="assistant-token loss")
ax[2].set(title="(c) SFT validation loss, English", xlabel="SFT step")
ax[1].legend()
fig.tight_layout(w_pad=1.2)
save(fig, "fig_training")

# ---------------------------------------------------------------- Figure: judge (pointwise by language + pairwise)
prompts = {p["id"]: p for p in jsonl("eval/prompts_eval.jsonl")}
verd = jsonl("eval/judge/verdicts.jsonl")
scores = {}
for v in verd:
    if v["kind"] == "point":
        scores.setdefault(v["model"], []).append((prompts[v["id"]]["expected_lang"], v["verdict"]["overall"]))
rng = random.Random(0)


def boot(xs, n=4000):
    xs = np.array(xs, float)
    means = [xs[np.array([rng.randrange(len(xs)) for _ in range(len(xs))])].mean() for _ in range(n)]
    return xs.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


order = ["base", "instruct", "S0_direct", "S1_cpt", "S2_final"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.05, 1]})
w = 0.38
for li, (lang, hatch) in enumerate([("ur", None), ("en", "////")]):
    for i, m in enumerate(order):
        mu, lo, hi = boot([s for l, s in scores[m] if l == lang])
        ax[0].bar(i + (li - 0.5) * w, mu, w * 0.95, color=MODEL[m][1], edgecolor=INK, linewidth=0.4, hatch=hatch,
                  yerr=[[mu - lo], [hi - mu]], error_kw=dict(lw=0.7, capsize=1.8, ecolor=INK))
ax[0].set_xticks(range(len(order)), ["Qwen\nbase", "Qwen\nInstruct", "S0\ndirect", "S1\nCPT 20M", "S2\n(ours)"], fontsize=6.6)
ax[0].set(title="(a) Pointwise judge score, 95% bootstrap CI", ylabel="overall score (1-10)", ylim=(0, 6))
from matplotlib.patches import Patch  # noqa: E402
ax[0].legend(handles=[Patch(facecolor="white", edgecolor=INK, label="Urdu prompts"),
                      Patch(facecolor="white", edgecolor=INK, hatch="////", label="English prompts")], loc="upper left")
pw = load("eval/judge/summary.json")["pairwise"]
rows = [("S2 vs Qwen Instruct", "S2_final vs instruct", "S2_final", "instruct"),
        ("S1 vs S0 (Q2)", "S1_cpt vs S0_direct", "S1_cpt", "S0_direct"),
        ("S2 vs S1", "S2_final vs S1_cpt", "S2_final", "S1_cpt")]
for i, (lab, key, a, b) in enumerate(rows[::-1]):
    d = pw[key]
    wa, wb, t = d[f"{a}_wins"], d[f"{b}_wins"], d["ties_or_inconsistent"]
    n = d["n"]
    ax[1].barh(i, wa / n, color=MODEL[a][1], edgecolor=INK, linewidth=0.4)
    ax[1].barh(i, t / n, left=wa / n, color="#eceff3", edgecolor=INK, linewidth=0.4)
    ax[1].barh(i, wb / n, left=(wa + t) / n, color=MODEL[b][1], edgecolor=INK, linewidth=0.4)
    ax[1].text(0.015, i, f"{wa}", va="center", fontsize=6.8, color="white" if a in ("S2_final", "S1_cpt") else INK, weight="bold")
    ax[1].text(0.985, i, f"{wb}", va="center", ha="right", fontsize=6.8, color=INK, weight="bold")
    ax[1].text((wa + t / 2) / n, i, f"{t}", va="center", ha="center", fontsize=6.2, color="#555")
ax[1].set_yticks(range(3), [r[0] for r in rows[::-1]], fontsize=7)
ax[1].set(title="(b) Pairwise, order-swapped (150 prompts)", xlabel="share of prompts: left wins / tie / right wins", xlim=(0, 1))
ax[1].grid(axis="y", visible=False)
fig.tight_layout(w_pad=1.5)
save(fig, "fig_judge")

# ---------------------------------------------------------------- Figure: judge by category (heatmap)
summ = load("eval/judge/summary.json")["pointwise"]
cats = ["qa_ur", "instruct_ur", "summarize_ur", "translate_en2ur", "codeswitch", "qa_en", "instruct_en", "summarize_en", "translate_ur2en"]
cat_lab = ["Urdu\nQA", "Urdu\ninstruct.", "Urdu\nsummary", "Transl.\nen to ur", "Code-\nswitched", "English\nQA", "English\ninstruct.", "English\nsummary", "Transl.\nur to en"]
M = np.array([[summ[m]["by_category"][c] for c in cats] for m in order])
fig, ax = plt.subplots(figsize=(7.0, 2.0))
im = ax.imshow(M, cmap="Blues", vmin=1, vmax=7, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.8, color="white" if M[i, j] > 4.3 else INK)
ax.set_xticks(range(len(cats)), cat_lab, fontsize=6.6)
ax.set_yticks(range(len(order)), [MODEL[m][0] for m in order], fontsize=6.8)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.axvline(4.5, color="white", lw=2.5)
ax.set_title("Mean pointwise judge score by prompt category (1-10)")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.ax.tick_params(labelsize=6)
cb.outline.set_visible(False)
save(fig, "fig_categories")

# ---------------------------------------------------------------- Figure: tokenizer compression curve
cc = load("tokenizer_ext/compression_curve.json")
fig, ax = plt.subplots(figsize=(3.3, 2.05))
ax.plot([c["words"] / 1000 for c in cc], [c["tokens_per_word"] for c in cc], "-o", ms=3, color=MODEL["S2_final"][1], lw=1.4)
ax.axhline(1.16, ls=":", color=GREY, lw=1)
ax.text(29.5, 1.135, "our Assignment 1 BPE: 1.16", fontsize=6.2, ha="right", color="#555", va="top")
ax.axvspan(4.4, 5.6, color=MIX["V1_ext_u75"], alpha=0.18, lw=0)
ax.annotate("chosen: 5k words\n= 8,800 new tokens, 1.40", (5, 1.40), xytext=(8, 2.25), fontsize=6.4,
            arrowprops=dict(arrowstyle="->", lw=0.6, color="#555"))
ax.annotate("Qwen2.5: 3.07", (0, 3.07), xytext=(3, 2.95), fontsize=6.4)
ax.set(xlabel="Urdu words added (thousands)", ylabel="tokens per Urdu word", ylim=(1, 3.3))
save(fig, "fig_tokenizer")
print("figures written to", OUT)
