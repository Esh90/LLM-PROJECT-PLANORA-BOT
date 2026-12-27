"""Static HTML sections of the PlanoraBot site (hero, features, model cards, insights, footer).

Every number shown here comes from the project's evaluation files (demo/results.json, results/eval/*,
eval/judge/summary.json) or the report; nothing is invented for decoration.
"""

_LOGO_N = [0]

# The PlanoraBot mark: a rounded diamond ring cut by an S-curve, with a dot at its heart.
LOGO_MARK = (
    '<rect x="12.6" y="12.6" width="22.8" height="22.8" rx="6.4" transform="rotate(45 24 24)" stroke="{fg}" stroke-width="3.2"/>'
    '<path d="M11.2 21.2C15.4 18.4 19.6 26.8 24 24C28.4 21.2 32.6 29.6 36.8 26.8" stroke="{fg}" stroke-width="3.2" stroke-linecap="round"/>'
    '<path d="M19.2 15.6C21.9 14.2 26.1 14.2 28.8 15.6M19.2 32.4C21.9 33.8 26.1 33.8 28.8 32.4" stroke="{fg}" stroke-width="2.2" stroke-linecap="round" opacity=".55"/>'
    '<circle cx="24" cy="24" r="2.6" fill="{dot}"/>'
)


def logo():
    """Black tile, white-to-silver mark. Each copy gets its own gradient ids so several can share a page."""
    _LOGO_N[0] += 1
    n = _LOGO_N[0]
    return (f'<svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            f'<defs><linearGradient id="pbbg{n}" x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0" stop-color="#2a2a2e"/><stop offset="1" stop-color="#050505"/></linearGradient>'
            f'<linearGradient id="pbfg{n}" x1="10" y1="8" x2="38" y2="40" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#9c9ca2"/></linearGradient></defs>'
            f'<rect x="0.6" y="0.6" width="46.8" height="46.8" rx="12" fill="url(#pbbg{n})" stroke="rgba(255,255,255,0.28)" stroke-width="1.2"/>'
            + LOGO_MARK.format(fg=f"url(#pbfg{n})", dot="#ffffff") + '</svg>')


def favicon_svg():
    return ('<svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<rect width="48" height="48" rx="12" fill="#0a0a0b"/>' + LOGO_MARK.format(fg="#ffffff", dot="#ffffff") + '</svg>')


def _i(path, sw=1.6):
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{path}</svg>')


IC = {
    "asterisk": _i('<path d="M12 3v18M4.2 7.5l15.6 9M4.2 16.5l15.6-9"/>', 2.4),
    "check": _i('<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.6 2.5L16 9.5"/>'),
    "flame": _i('<path d="M12 21c-3.9 0-6.5-2.6-6.5-6.2 0-3.4 2.4-5.2 3.6-8.3.5 2 1.6 3 2.6 3.6.3-2.6 1.6-4.8 3.6-6.6.2 3.4 3.2 5.6 3.2 10 0 4.2-2.6 7.5-6.5 7.5z"/>'),
    "chat": _i('<path d="M4 5h16v11H8l-4 4z"/><path d="M8 9h8M8 12.5h5"/>'),
    "globe": _i('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.8 5.6 3.8 9s-1.2 6.4-3.8 9c-2.6-2.6-3.8-5.6-3.8-9S9.4 5.6 12 3z"/>'),
    "translate": _i('<path d="M4 5h9M8.5 3v2c0 4-2.2 7-5 8.5M6 9c1.3 2.2 3.3 3.8 6 4.6"/><path d="M13 21l4-10 4 10M14.4 17.5h5.2"/>'),
    "chip": _i('<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>'),
    "open": _i('<path d="M8 8l-5 4 5 4M16 8l5 4-5 4M13.5 5l-3 14"/>'),
    "spark": _i('<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 15l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/>'),
    "planet": _i('<circle cx="12" cy="12" r="5.5"/><path d="M3.2 15.6c-1.3 2 .1 3.1 3.4 2.4 3.3-.7 8-3 11.3-5.6 3.3-2.6 4.6-4.7 3-5.4-.9-.4-2.4-.2-4.1.4"/>'),
    "arrow": _i('<path d="M5 12h14M13 6l6 6-6 6"/>'),
    "layers": _i('<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>'),
    "scale": _i('<path d="M12 3v18M5 7h14M5 7l-3 7a3.5 3.5 0 006 0zM19 7l-3 7a3.5 3.5 0 006 0z"/>'),
}

STAR = """<svg class="star" viewBox="0 0 48 48" fill="#fff" aria-hidden="true"><path d="M24 4l4.2 15.8L44 24l-15.8 4.2L24 44l-4.2-15.8L4 24l15.8-4.2z"/>
<path d="M11 6l1.3 4.7L17 12l-4.7 1.3L11 18l-1.3-4.7L5 12l4.7-1.3z" opacity=".8"/></svg>"""


def badge(text, icon="asterisk"):
    return f'<span class="pb-badge">{IC[icon]}{text}</span>'


# --------------------------------------------------------------------------- nav + hero (landing view)
def hero():
    return f"""
<nav class="pb-nav" id="pb-home">
  <div class="pb-logo">{logo()}<span>PlanoraBot</span></div>
  <div class="pb-links">
    <a href="#home">Home</a><a href="#pb-why">Why Us</a><a href="#pb-features">Features</a>
    <a href="#pb-findings">Research</a><a href="#results">Results</a><a href="#pb-footer">About</a>
  </div>
  <div class="pb-cta"><a class="plain" href="#pb-features">Learn More</a><a class="pb-btn pb-light sm" href="#chat">Try It Now</a></div>
</nav>
<section class="pb-hero">
  <div class="pb-lamp"></div><div class="pb-beam"></div>
  <h1>Empower Every Conversation<br>with Urdu-First Intelligence</h1>
  <div class="pb-ur">اردو اور انگریزی میں بات کرنے والا آپ کا ذہین ساتھی</div>
  <p class="pb-sub">A bilingual Urdu and English assistant built on Qwen2.5-0.5B.</p>
  <div class="pb-actions"><a class="pb-btn pb-light" href="#chat">Try Now</a><a class="pb-btn pb-ghost" href="#pb-features">Learn More</a></div>
  <div class="pb-glow"></div>
</section>
"""


def app_nav():
    return f"""<nav class="pb-nav pb-appnav">
  <div class="pb-cta"><a class="plain" href="#results">Results</a><a class="pb-btn pb-ghost sm" href="#home">&larr; Back to Home</a></div>
</nav>"""


def chrome(model_label):
    return f"""<div class="pb-chrome"><div class="pb-dots"><i></i><i></i><i></i></div>
<span class="pb-ic">&#9634; &lsaquo; &rsaquo;</span><div class="pb-url">&#128274; planorabot.ai</div>
<span class="pb-ic">&#8635; &#8679; &#65291; &#10697;</span></div>"""


def side_head():
    return (f'<div class="pb-side-head">{logo()}<span>PlanoraBot</span>'
            f'<button class="pb-burger pb-burger-side" type="button" title="Hide the sidebar" '
            f'aria-label="Hide sidebar">{BURGER}</button></div>')


def side_label(text):
    return f'<div class="pb-side-label"><span>{text}</span></div>'


BURGER = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">'
          '<path d="M4 6.5h16M4 12h16M4 17.5h16"/></svg>')


def crumb(status_html):
    """Top bar of the chat app: sidebar toggle, model name, load status, and the way back to the site."""
    return (f'<div class="pb-crumb"><div class="l"><button class="pb-burger pb-burger-top" type="button" title="Show the sidebar" '
            f'aria-label="Show sidebar">{BURGER}</button><b>PlanoraBot v1.0 &middot; 0.5B</b></div>'
            f'<div class="r">{status_html}<a class="pb-toplink" href="#results">Results</a>'
            f'<a class="pb-toplink pb-home" href="#home">&larr; Home</a></div></div>')


def status(state, text):
    return f'<span class="pb-status {state}"><i></i>{text}</span>'


def empty_state():
    return f"""<div class="pb-empty"><div class="pb-mark">{logo().replace('<svg ', '<svg width="48" height="48" ', 1)}</div>
<h3>Unleash AI with PlanoraBot: Urdu-First<br>Conversations at Your Fingertips</h3>
<p>Ask in Urdu, English or a mix of both. PlanoraBot answers in your language, translates, summarises and explains.</p></div>"""


# --------------------------------------------------------------------------- built with
def built_with():
    names = [("layers", "Qwen2.5"), ("spark", "Hugging Face"), ("flame", "PyTorch"), ("chip", "Kaggle T4"),
             ("open", "Gradio"), ("scale", "Claude judge"), ("globe", "FineWeb")]
    items = "".join(f"<span>{IC[i]}{n}</span>" for i, n in names)
    return f'<section class="pb-strip"><p>Built With the Tools That Drive Open Research</p><div class="pb-logos">{items}</div></section>'


# --------------------------------------------------------------------------- why
def why():
    cards = [("chat", "4.48", "Urdu-First<br>Fluency"), ("globe", "97%", "Replies in<br>Your Language"),
             ("scale", "67%", "Judged Better<br>than Qwen-Instruct"), ("chip", "0.5B", "Runs on<br>a Laptop CPU"),
             ("open", "100%", "Open and<br>Reproducible")]
    html = "".join(f'<div class="pb-why"><div class="pb-rings"><span></span>{IC[i]}</div><div class="v">{v}</div>'
                   f'<h4>{t}</h4></div>' for i, v, t in cards)
    return f"""<section class="pb-section" id="pb-why"><div class="pb-arc"></div>
{badge("Why Choose PlanoraBot")}
<h2 class="pb-h2">Revolutionize Urdu Communication Now</h2>
<p class="pb-lead">Small enough to run anywhere, fluent enough to speak Urdu naturally.</p>
<div class="pb-why-grid">{html}</div></section>"""


# --------------------------------------------------------------------------- features bento
def features():
    pins = [("Wikipedia", 22, 26), ("FineWeb-2", 60, 12), ("CC-100", 76, 46), ("UFAL", 30, 58), ("Hum Sub", 54, 66),
            ("Wikisource", 8, 44)]
    pin_html = "".join(f'<div class="pb-pin" style="left:{x}%;top:{y}%"><em>{n}</em><i></i></div>' for n, x, y in pins)
    nodes = [("urdu-instruct", 50, 0), ("XL-Sum", 93, 25), ("Aya", 93, 75), ("Alpaca", 50, 100), ("Dolly", 7, 75), ("ChatML", 7, 25)]
    node_html = "".join(f'<div class="node" style="left:{x}%;top:{y}%"><span>{n}</span></div>' for n, x, y in nodes)
    checks = ["Perplexity and bits per byte", "Belebele comprehension", "chrF and language fidelity", "Claude Opus 5.6 judge"]
    check_html = "".join(f"<div>{IC['check']}{c}</div>" for c in checks)
    pills = "".join(f"<span>{p}</span>" for p in ["150 prompts", "1,650 judge calls", "Order-swapped pairs"])
    return f"""<section class="pb-section pb-left" id="pb-features">
<div class="pb-features-head"><div>{badge("Powerful Features")}
<h2 class="pb-h2">Innovative Solutions at Your Fingertips</h2>
<p class="pb-lead">A clean Urdu corpus, a careful two-stage recipe and an honest evaluation.</p></div>
<a class="pb-btn pb-light sm" href="#chat">Try PlanoraBot {IC['arrow']}</a></div>
<div class="pb-bento">
  <div class="pb-card"><div class="pb-art"><div class="pb-globe"></div>{pin_html}</div>
    <h4>Six-Source Urdu Corpus</h4><p>1.10 GB of clean Urdu, 133M words.</p></div>
  <div class="pb-card"><div class="pb-art"><div class="pb-term">
    <b>$ train_cpt.py</b> --urdu-share 0.75 --tokens 100M<br>
    ddp: 2&times;T4 &middot; fp16 &middot; 8-bit AdamW
    <div class="bar"><i></i></div>
    urdu bpb <b>1.433 &rarr; 0.771</b></div></div>
    <h4>Continual Pre-training</h4><p>100M tokens, 75% Urdu, 25% English replay.</p></div>
  <div class="pb-card"><div class="pb-art"><div class="pb-orbit"><div class="ring r1"></div><div class="ring r2"></div>
    <div class="ring r3"></div><div class="spin">{node_html}</div>{STAR}</div></div>
    <h4>Bilingual Instruction Tuning</h4><p>54.7k Urdu and English conversations.</p></div>
  <div class="pb-card pb-wide"><div class="txt"><h4>Evaluated, Not Assumed</h4>
    <p>Four independent lenses on every model.</p>
    <div class="pb-checks">{check_html}</div><div class="pb-pills">{pills}</div></div>
    <div class="pb-tile-wrap"><div class="pb-tile">{logo()}</div></div></div>
</div></section>"""


# --------------------------------------------------------------------------- model cards
def models(r):
    base, ins, ours = r["Qwen2.5-0.5B (base)"], r["Qwen2.5-0.5B-Instruct"], r["S2: CPT 100M + SFT (ours)"]

    def plan(icon, name, tag, m, items, hl=False, btn="Try PlanoraBot"):
        li = "".join(f"<li>{IC['flame']}{x}</li>" for x in items)
        return (f'<div class="pb-plan{" hl" if hl else ""}"><div class="ic">{IC[icon]}</div><h4>{name}</h4>'
                f'<div class="tag">{tag}</div><div class="price">'
                f'<b class="ur-v">{m["urdu_ppl"]:.2f}</b><b class="en">{m["eng_ppl"]:.2f}</b>'
                f'<small class="ur-v">/ Urdu perplexity</small><small class="en">/ English perplexity</small></div>'
                f'<ul>{li}</ul><a class="pb-btn {"pb-light" if hl else "pb-ghost"}" href="#chat">{btn}</a></div>')

    cards = (
        plan("flame", "Qwen2.5 Base", "Pretrained only", base,
             [f"Urdu replies: {base['fidelity_ur']:.0%}", f"chrF en&rarr;ur: {base['chrf_en2ur']:.1f}", "Urdu judge: 1.05 / 10"])
        + plan("spark", "PlanoraBot S2", "Our released model", ours,
               [f"Urdu replies: {ours['fidelity_ur']:.0%}", f"chrF en&rarr;ur: {ours['chrf_en2ur']:.1f} (best)",
                "Urdu judge: 1.97 / 10 (best)"], hl=True, btn="Chat With PlanoraBot")
        + plan("planet", "Qwen2.5 Instruct", "Official chat model", ins,
               [f"Urdu replies: {ins['fidelity_ur']:.0%}", f"chrF en&rarr;ur: {ins['chrf_en2ur']:.1f}", "English judge: 4.47 / 10 (best)"])
    )
    return f"""<section class="pb-section" id="pb-models">
{badge("Model Lineup", "layers")}
<h2 class="pb-h2">Choose the Model That Fits Your Language</h2>
<p class="pb-lead">Same 0.5B size, three very different assistants. Lower perplexity is better.</p>
<input class="pb-radio" type="radio" name="pbt" id="pbt-ur" checked><input class="pb-radio" type="radio" name="pbt" id="pbt-en">
<div class="pb-toggle"><label for="pbt-ur">Urdu</label><label for="pbt-en">English</label></div>
<div class="pb-plans">{cards}</div></section>"""


# --------------------------------------------------------------------------- insights
def insights(r, judge=None):
    order = ["Qwen2.5-0.5B (base)", "Qwen2.5-0.5B-Instruct", "S0: direct SFT", "S1: CPT 20M + SFT", "S2: CPT 100M + SFT (ours)"]
    short = {"Qwen2.5-0.5B (base)": "Qwen base", "Qwen2.5-0.5B-Instruct": "Qwen Instruct", "S0: direct SFT": "S0 direct SFT",
             "S1: CPT 20M + SFT": "S1 CPT 20M", "S2: CPT 100M + SFT (ours)": "PlanoraBot S2"}
    bars = "".join(
        f'<div class="pb-bar{" ours" if "ours" in n else ""}"><span>{short[n]}</span>'
        f'<div class="track"><div class="fill" style="width:{r[n]["urdu_ppl"] / 15.5 * 100:.1f}%"></div></div>'
        f'<span class="val">{r[n]["urdu_ppl"]:.2f}</span></div>' for n in order)
    pairs = [("PlanoraBot S2 vs Qwen Instruct", 100, 7, 43, "p &lt; 10<sup>-5</sup>"),
             ("CPT + SFT vs direct SFT", 78, 19, 53, "p = 0.036"),
             ("100M vs 20M CPT", 56, 32, 62, "tie")]
    split = "".join(
        f'<div class="pb-split-row">{t}<div class="pb-split"><i class="w" style="width:{w / 1.5:.1f}%">{w / 1.5:.0f}%</i>'
        f'<i class="t" style="width:{ti / 1.5:.1f}%"></i><i class="l" style="width:{lo / 1.5:.1f}%">{lo / 1.5:.0f}%</i></div>'
        f'<div class="meta"><span>{w} wins &middot; {lo} losses</span><span>{p}</span></div></div>'
        for t, w, ti, lo, p in pairs)
    return f"""<section class="pb-section" id="pb-insights">
{badge("Smart Insights", "spark")}
<h2 class="pb-h2">Results That Speak for Themselves</h2>
<div class="pb-kpis">
  <div class="pb-card pb-kpi"><b>3.1&times;</b><span>Lower Urdu perplexity</span></div>
  <div class="pb-card pb-kpi"><b>97%</b><span>Urdu replies to Urdu</span></div>
  <div class="pb-card pb-kpi"><b>67%</b><span>Wins vs Qwen-Instruct</span></div>
  <div class="pb-card pb-kpi"><b>12.8 h</b><span>Total training time</span></div>
</div>
<div class="pb-charts">
  <div class="pb-card pb-chart"><h4>Urdu perplexity <small>(lower is better)</small></h4>{bars}</div>
  <div class="pb-card pb-chart"><h4>Head-to-head, judged by Claude Opus 5.6</h4>{split}</div>
</div></section>"""


def findings():
    cards = [("Q1 &middot; Data mixture", "75%", "Urdu share chosen"),
             ("Q2 &middot; Training recipe", "5.58 vs 8.54", "Urdu PPL, CPT + SFT vs SFT"),
             ("Ablation &middot; Tokenizer", "2.2&times;", "shorter Urdu, not kept")]
    html = "".join(f'<div class="pb-card pb-find"><div class="q">{q}</div><div class="big">{v}</div><small>{t}</small></div>'
                   for q, v, t in cards)
    return f"""<section class="pb-section" id="pb-findings">
{badge("Research Questions", "scale")}
<h2 class="pb-h2">What We Set Out to Learn</h2>
<div class="pb-finds">{html}</div>
<div class="pb-more"><a class="pb-btn pb-ghost" href="#results">See All Results &rarr;</a></div></section>"""


# --------------------------------------------------------------------------- footer
def _streaks():
    """Light streaks that fan out at both ends and bundle through the middle of the wordmark."""
    lines, comets = [], []
    for i in range(16):
        yl, yr, ym = 40 + i * 15, 70 + (15 - i) * 11, 150 + (i - 7.5) * 1.6
        d = f"M-20,{yl:.0f} C 260,{yl:.0f} 380,{ym:.1f} 600,{ym:.1f} S 940,{yr:.0f} 1220,{yr:.0f}"
        lines.append(f'<path d="{d}" stroke="rgba(255,255,255,{0.10 + (i % 4) * 0.05:.2f})" stroke-width="0.8"/>')
        if i % 3 == 0:
            comets.append(f'<path class="comet" d="{d}" style="animation-delay:-{i * 0.7:.1f}s"/>')
    return ('<svg class="pb-streaks" viewBox="0 0 1200 300" preserveAspectRatio="none" fill="none" aria-hidden="true">'
            + "".join(lines) + "".join(comets) + "</svg>")


def footer(repo_url, model_url):
    return f"""<footer class="pb-footer" id="pb-footer">
<div class="pb-fcols">
  <div><h6>Project</h6><a href="{repo_url}" target="_blank">Repository</a><a href="{model_url}" target="_blank">Model Weights</a><a href="{repo_url}/tree/main/report" target="_blank">Report</a></div>
  <div><h6>Try It</h6><a href="#chat">Chat</a><a href="#chat">Compare Models</a><a href="#chat">Tokenizer Lab</a><a href="#chat">Explorer</a></div>
  <div><h6>Research</h6><a href="#results">Data Mixture</a><a href="#results">Training Recipe</a><a href="#results">Tokenizer</a></div>
  <div><h6>Results</h6><a href="#results">All Results</a><a href="#results">Model Lineup</a><a href="#home">Home</a></div>
  <div><h6>Team</h6><span>Esha Shabbir</span><span>Abeera Amir</span><span>Uswa Khan</span></div>
  <div><h6>Course</h6><span>CS 417 &middot; LLMs</span><span>NUST SEECS</span><span>2026</span></div>
</div>
<div class="pb-wordwrap"><div class="pb-word">PlanoraBot</div>{_streaks()}</div>
</footer>"""


# --------------------------------------------------------------------------- results page (#results)
_ROWS = [("Qwen2.5-0.5B (base)", "Qwen2.5 base", "base"), ("Qwen2.5-0.5B-Instruct", "Qwen2.5 Instruct", "instruct"),
         ("S0: direct SFT", "S0 &middot; direct SFT", "S0_direct"), ("S1: CPT 20M + SFT", "S1 &middot; CPT 20M + SFT", "S1_cpt"),
         ("S2: CPT 100M + SFT (ours)", "S2 &middot; PlanoraBot", "S2_final")]


def results_table(r, judge):
    judge = judge or {}
    cols = [("Urdu PPL", lambda m, k: m["urdu_ppl"], "{:.2f}", min), ("English PPL", lambda m, k: m["eng_ppl"], "{:.2f}", min),
            ("Belebele ur", lambda m, k: m["belebele_ur"] * 100, "{:.1f}", max),
            ("Belebele en", lambda m, k: m["belebele_en"] * 100, "{:.1f}", max),
            ("Urdu replies", lambda m, k: m["fidelity_ur"] * 100, "{:.0f}%", max),
            ("chrF en&rarr;ur", lambda m, k: m["chrf_en2ur"], "{:.1f}", max), ("chrF ur&rarr;en", lambda m, k: m["chrf_ur2en"], "{:.1f}", max),
            ("Judge ur", lambda m, k: judge.get(k, {}).get("ur"), "{:.2f}", max),
            ("Judge en", lambda m, k: judge.get(k, {}).get("en"), "{:.2f}", max)]
    vals = [[f(r[n], k) for _, f, _, _ in cols] for n, _, k in _ROWS]
    best = []
    for j, (_, _, _, pick) in enumerate(cols):
        got = [v[j] for v in vals if v[j] is not None]
        best.append(pick(got) if got else None)
    head = "".join(f"<th>{c}</th>" for c, _, _, _ in cols)
    body = ""
    for (n, label, _), row in zip(_ROWS, vals):
        cells = "".join(f'<td class="{"best" if v is not None and v == best[j] else ""}">{"&ndash;" if v is None else cols[j][2].format(v)}</td>'
                        for j, v in enumerate(row))
        body += f'<tr class="{"ours" if "ours" in n else ""}"><td class="name">{label}</td>{cells}</tr>'
    return (f'<div class="pb-card pb-tablecard"><h4>Every model, every metric <small>(best in each column in bold)</small></h4>'
            f'<div class="pb-tscroll"><table class="pb-rtable"><thead><tr><th>Model</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'
            f'<p class="pb-note">PPL = perplexity on held-out text (lower is better). Belebele = reading-comprehension accuracy. '
            f'chrF = translation quality on FLORES. Judge = mean score out of 10 from Claude Opus 5.6.</p></div>')


def research_details():
    cards = [("Q1 &middot; Data mixture", "75% Urdu",
              "More Urdu helps Urdu, but a little English keeps the model stable. We kept a 75 / 25 Urdu&ndash;English mix."),
             ("Q2 &middot; Training recipe", "5.58 vs 8.54",
              "Pre-training on Urdu before SFT beats SFT alone: Urdu perplexity drops from 8.54 to 5.58 with the same SFT data."),
             ("Ablation &middot; Tokenizer", "+8,800 tokens",
              "New Urdu tokens make text 2.2&times; shorter, but gave a worse model at our training budget, so we left them out.")]
    html = "".join(f'<div class="pb-card pb-find detail"><div class="q">{q}</div><div class="big">{v}</div><p>{t}</p></div>'
                   for q, v, t in cards)
    return f'<section class="pb-section" id="pb-research">{badge("Research Questions", "scale")}<h2 class="pb-h2">What We Learned</h2><div class="pb-finds">{html}</div></section>'


def results_page(r, judge):
    nav = f"""<nav class="pb-nav pb-resnav">
  <div class="pb-links"><a href="#pb-insights">Insights</a><a href="#pb-table">Full Table</a><a href="#pb-models">Models</a><a href="#pb-research">Research</a></div>
  <div class="pb-cta"><a class="plain" href="#home">&larr; Home</a><a class="pb-btn pb-light sm" href="#chat">Try It Now</a></div>
</nav>"""
    head = f"""<section class="pb-reshead">{badge("Full Results", "spark")}
<h1 class="pb-h2">Results &amp; Models</h1>
<p class="pb-lead">Five Qwen2.5-0.5B variants on 150 bilingual prompts and four automatic benchmarks.</p></section>"""
    table = f'<section class="pb-section" id="pb-table">{results_table(r, judge)}</section>'
    return nav + head + insights(r) + table + models(r) + research_details()
