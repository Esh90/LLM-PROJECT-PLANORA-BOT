"""Figures and tables for the report, from the run histories and evaluation outputs.

Inputs (downloaded from the Kaggle kernels into results/):
  results/cpt/<run>/history.json      CPT runs (A1-A4, V1, M)
  results/sft/<run>/history.json      SFT runs (S0-S2)
  results/eval/auto_metrics.json      perplexity, bits per byte, Belebele, generation speed
  eval/judge/summary.json             LLM judge
Outputs: report/figures/*.png and report/tables.json

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
COLORS = {"A1_u100": "#b2182b", "A2_u90": "#ef8a62", "A3_u75": "#2166ac", "A4_u50": "#67a9cf",
          "V1_ext_u75": "#1b7837", "M_main": "#1b7837"}
LABELS = {"A1_u100": "100% Urdu", "A2_u90": "90% Urdu", "A3_u75": "75% Urdu", "A4_u50": "50% Urdu",
          "V1_ext_u75": "75% Urdu, extended vocab", "M_main": "Main CPT"}


def histories(kind):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, kind, "*", "history.json"))):
        out[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    return out


def cpt_figures(h):
    runs = [r for r in ["A1_u100", "A2_u90", "A3_u75", "A4_u50"] if r in h]
    if not runs:
        return {}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for r in runs + [x for x in ["V1_ext_u75"] if x in h]:
        v = h[r]["val"]
        steps = [p["step"] * h[r]["run"]["global_batch_rows"] * h[r]["run"]["seq_len"] / 1e6 for p in v]
        axes[0].plot(steps, [p["urdu"]["bits_per_byte"] for p in v], color=COLORS[r], label=LABELS[r], lw=1.4)
        axes[1].plot(steps, [p["eng"]["bits_per_byte"] for p in v], color=COLORS[r], lw=1.4)
    axes[0].set(title="Held-out Urdu", xlabel="training tokens (M)", ylabel="bits per byte")
    axes[1].set(title="Held-out English", xlabel="training tokens (M)", ylabel="bits per byte")
    axes[0].legend(fontsize=6.5)
    # trade-off: final Urdu vs English bits per byte (lower is better on both)
    pts = {}
    for r in runs:
        last = h[r]["val"][-1]
        pts[r] = (last["urdu"]["bits_per_byte"], last["eng"]["bits_per_byte"])
        axes[2].scatter(*pts[r], color=COLORS[r], s=28, zorder=3)
        axes[2].annotate(LABELS[r].split(",")[0], pts[r], textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    base = h[runs[0]]["val"][0]
    axes[2].scatter(base["urdu"]["bits_per_byte"], base["eng"]["bits_per_byte"], marker="x", color="black", s=28)
    axes[2].annotate("base model", (base["urdu"]["bits_per_byte"], base["eng"]["bits_per_byte"]),
                     textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    axes[2].set(title="Trade-off after 20M tokens", xlabel="Urdu bits per byte", ylabel="English bits per byte")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cpt_mix.png"))
    plt.close(fig)
    return {r: {"urdu_bpb": round(pts[r][0], 4), "eng_bpb": round(pts[r][1], 4)} for r in pts} | {
        "base": {"urdu_bpb": base["urdu"]["bits_per_byte"], "eng_bpb": base["eng"]["bits_per_byte"]}}


def sft_figure(h):
    if not h:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    for i, lang in enumerate(["ur", "en"]):
        for r, hist in h.items():
            # periodic evals use a fixed 300-example subset; the last entry is the full
            # validation set, so it is drawn as a separate marker, not joined to the curve
            v = hist["val"]
            line, = axes[i].plot([p["step"] for p in v[:-1]], [p[lang] for p in v[:-1]], label=r, lw=1.4)
            axes[i].plot([v[-1]["step"]], [v[-1][lang]], marker="D", ms=4, color=line.get_color(), ls="none")
        axes[i].set(title=f"SFT validation loss ({'Urdu' if lang == 'ur' else 'English'})", xlabel="step", ylabel="loss")
    axes[0].plot([], [], marker="D", ms=4, color="0.4", ls="none", label="full val set")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sft_curves.png"))
    plt.close(fig)


def judge_figure():
    """Left: pointwise judge score by expected response language (bootstrap 95% CI).
    Right: pairwise win / tie / loss from the order-swapped comparisons."""
    path = os.path.join(ROOT, "eval", "judge", "summary.json")
    if not os.path.exists(path):
        return {}
    import numpy as np
    s = json.load(open(path))
    lang = {json.loads(l)["id"]: json.loads(l)["expected_lang"]
            for l in open(os.path.join(ROOT, "eval", "prompts_eval.jsonl"), encoding="utf-8")}
    scores = {}
    for l in open(os.path.join(ROOT, "eval", "judge", "verdicts.jsonl"), encoding="utf-8"):
        v = json.loads(l)
        if v["kind"] == "point" and "overall" in v["verdict"]:
            scores.setdefault((v["model"], lang[v["id"]]), []).append(v["verdict"]["overall"])
    order = ["base", "instruct", "S0_direct", "S1_cpt", "S2_final"]
    rng = np.random.default_rng(0)
    by_lang = {}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    for j, (lg, col) in enumerate([("ur", "#1f6f5c"), ("en", "#9aa5b1")]):
        means, lo, hi = [], [], []
        for m in order:
            x = np.array(scores.get((m, lg), [np.nan]))
            boot = rng.choice(x, (2000, len(x))).mean(1)
            means.append(x.mean()); lo.append(x.mean() - np.percentile(boot, 2.5)); hi.append(np.percentile(boot, 97.5) - x.mean())
            by_lang.setdefault(m, {})[lg] = round(float(x.mean()), 2)
        pos = np.arange(len(order)) + (j - 0.5) * 0.38
        ax.bar(pos, means, 0.38, yerr=[lo, hi], color=col, capsize=2, label="Urdu prompts" if lg == "ur" else "English prompts")
    ax.set_xticks(range(len(order)), ["base", "instruct", "S0", "S1", "S2"])
    ax.set(ylabel="judge score (1-10)", ylim=(0, 7), title="Pointwise judge score")
    ax.legend(fontsize=6.5, frameon=False)
    pairs = list(s["pairwise"].items())
    for i, (name, r) in enumerate(pairs):
        x, y = name.split(" vs ")
        w, t, L = r[f"{x}_wins"] / r["n"], r["ties_or_inconsistent"] / r["n"], r[f"{y}_wins"] / r["n"]
        bx.barh(i, w, color="#1f6f5c"); bx.barh(i, t, left=w, color="#d9dee3"); bx.barh(i, L, left=w + t, color="#c0723a")
        bx.text(0.02, i, f"{w:.0%}", va="center", color="white", fontsize=7)
        bx.text(0.98, i, f"{L:.0%}", va="center", ha="right", color="white", fontsize=7)
    short = {"S2_final": "S2", "S1_cpt": "S1", "S0_direct": "S0", "instruct": "Instruct"}
    bx.set_yticks(range(len(pairs)), [" vs ".join(short.get(p, p) for p in n.split(" vs ")) for n, _ in pairs])
    bx.invert_yaxis()
    bx.set(xlim=(0, 1), xlabel="share of 150 prompts (left wins / tie / right wins)", title="Pairwise, order swapped")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "judge_overall.png"))
    plt.close(fig)
    s["by_lang"] = by_lang
    return s


def main():
    tables = {"cpt_mix": cpt_figures(histories("cpt"))}
    sft_figure(histories("sft"))
    tables["judge"] = judge_figure()
    auto = os.path.join(RES, "eval", "auto_metrics.json")
    if os.path.exists(auto):
        tables["auto"] = json.load(open(auto))
    json.dump(tables, open(os.path.join(ROOT, "report", "tables.json"), "w"), indent=1)
    print(json.dumps(tables, indent=1)[:3000])


if __name__ == "__main__":
    main()
