"""PlanoraBot: the web demo for our bilingual Urdu-English Qwen2.5-0.5B (CS 417 semester project).

Sections
  Hero + live app window   chat with PlanoraBot, compare three models, tokenizer lab, evaluation explorer
  Why / Features / Models  what the model is and how it was built
  Insights / Findings      results read from our evaluation files
Run
  python demo/app.py --model <huggingface-repo-id-or-local-folder>
  (or set PLANORABOT_MODEL; URDU_QWEN_MODEL is accepted too). Without a model the site still runs: the
  Evaluation Explorer, Tokenizer lab and all results work offline, and chat explains how to connect the weights.

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). NUST SEECS.
"""

import argparse
import html
import inspect
import json
import os
import sys
import re
import threading
import time

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import planora_ui as ui  # noqa: E402

# ----------------------------------------------------------------------------- configuration
# Paste your Hugging Face model id here once it is uploaded (or pass --model / set PLANORABOT_MODEL).
DEFAULT_MODEL_ID = "Esha2006/urdu-qwen2.5-0.5b-instruct"
REPO_URL = "https://github.com/Esh90/LLM-PROJECT"

OURS = "PlanoraBot S2 (ours)"
INSTRUCT = "Qwen2.5-0.5B-Instruct"
BASE = "Qwen2.5-0.5B (base)"


def resolve_model_id(cli_value=None):
    for v in (cli_value, os.environ.get("PLANORABOT_MODEL"), os.environ.get("URDU_QWEN_MODEL"), DEFAULT_MODEL_ID):
        if v and v.strip():
            return v.strip()
    local = os.path.join(ROOT, "models", "final")
    return local if os.path.isdir(local) else ""


MODELS = {OURS: resolve_model_id(), INSTRUCT: "Qwen/Qwen2.5-0.5B-Instruct", BASE: "Qwen/Qwen2.5-0.5B"}
SYSTEM = "You are a helpful bilingual assistant. Answer in the same language as the user: Urdu or English."
GR_MAJOR = int(gr.__version__.split(".")[0])

_cache, _lock = {}, threading.Lock()
_torch = None


def torch_mod():
    global _torch
    if _torch is None:
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        _torch = torch
    return _torch


def load_tokenizer(path):
    """AutoTokenizer, with a fallback for checkpoints saved by a newer transformers (e.g. v5 tokenizer_config)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        return AutoTokenizer.from_pretrained(path)
    except Exception:
        if os.path.isdir(path):
            tj = os.path.join(path, "tokenizer.json")
        else:
            from huggingface_hub import hf_hub_download
            tj = hf_hub_download(path, "tokenizer.json")
        return PreTrainedTokenizerFast(tokenizer_file=tj, eos_token="<|im_end|>", pad_token="<|endoftext|>")


def load(name):
    """Load (tokenizer, model) once per model name; ours is loaded from MODELS[OURS]."""
    path = MODELS[name]
    if not path:
        raise RuntimeError("not-configured")
    with _lock:
        key = (name, path)
        if key not in _cache:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch = torch_mod()
            cuda = torch.cuda.is_available()
            tok = load_tokenizer(path)
            dtype = torch.float16 if cuda else torch.float32
            try:  # transformers >= 4.56 calls it dtype; older versions torch_dtype
                model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
            model = model.to("cuda" if cuda else "cpu").eval()
            _cache[key] = (tok, model)
        return _cache[key]


# ----------------------------------------------------------------------------- evaluation data (offline)
def _jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _json(path, default):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


EVAL_MODELS = [("S2_final", "PlanoraBot S2 (ours)"), ("instruct", "Qwen2.5-0.5B-Instruct"), ("S1_cpt", "S1: CPT 20M + SFT"),
               ("S0_direct", "S0: direct SFT"), ("base", "Qwen2.5-0.5B (base)")]
CATEGORY = {"qa_ur": "Urdu Q&A", "qa_en": "English Q&A", "instruct_ur": "Urdu instructions", "instruct_en": "English instructions",
            "summarize_ur": "Urdu summary", "summarize_en": "English summary", "translate_en2ur": "Translate en→ur",
            "translate_ur2en": "Translate ur→en", "codeswitch": "Code-switched"}
PROMPTS = _jsonl(os.path.join(ROOT, "eval", "prompts_eval.jsonl"))
GENS = {k: {g["id"]: g["output"] for g in _jsonl(os.path.join(ROOT, "results", "eval", f"gen_{k}.jsonl"))} for k, _ in EVAL_MODELS}
POINT = {}
for v in _jsonl(os.path.join(ROOT, "eval", "judge", "verdicts.jsonl")):
    if v.get("kind") == "point":
        POINT[(v["model"], v["id"])] = v["verdict"]
BY_PROMPT = {p["prompt"].strip(): p for p in PROMPTS}
RESULTS = _json(os.path.join(HERE, "results.json"), {})
JUDGE_LANG = (_json(os.path.join(ROOT, "eval", "judge", "summary.json"), {}).get("by_lang")
              or _json(os.path.join(ROOT, "report", "tables.json"), {}).get("judge", {}).get("by_lang", {}))


def model_url():
    m = MODELS[OURS]
    return f"https://huggingface.co/{m}" if m and "/" in m and not os.path.isdir(m) else REPO_URL


def short(text, n=58):
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n - 1] + "…"


EX_CHOICES = [f"{p['id']} · {CATEGORY.get(p['category'], p['category'])} · {short(p['prompt'])}" for p in PROMPTS]


def explore(choice):
    if not choice:
        return ""
    pid = choice.split(" · ")[0]
    p = next((x for x in PROMPTS if x["id"] == pid), None)
    if p is None:
        return ""
    cards = []
    for key, label in EVAL_MODELS:
        out = GENS.get(key, {}).get(pid, "")
        v = POINT.get((key, pid))
        score = f'<span class="s">judge {v["overall"]}/10</span>' if v else ""
        why = (f'<div class="r"><b>Judge:</b> {html.escape(v.get("rationale", ""))}</div>' if v else "")
        cards.append(f'<div class="ex-card{" ours" if key == "S2_final" else ""}"><div class="h"><span class="n">{label}</span>'
                     f'{score}</div><div class="o" dir="auto">{html.escape(out)}</div>{why}</div>')
    return (f'<div class="ex-prompt"><div class="k">{CATEGORY.get(p["category"], p["category"])} · {pid}</div>'
            f'<div class="t" dir="auto">{html.escape(p["prompt"])}</div></div><div class="ex-grid">{"".join(cards)}</div>')


# ----------------------------------------------------------------------------- generation
def chat_prompt(history, message):
    msgs = [{"role": "system", "content": SYSTEM}]
    for m in history:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and not m["content"].startswith("⚠"):
            msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": message})
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return text + "<|im_start|>assistant\n"


def loop_cut(text):
    """Small models sometimes fall into a loop and repeat one line or phrase until max_new_tokens.
    Return the text cut back to the first copy once a line or phrase repeats 3 times in a row, else None."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 3 and lines[-1] == lines[-2] == lines[-3]:
        keep, seen = [], 0
        for raw in text.split("\n"):
            keep.append(raw)
            if raw.strip() == lines[-1]:
                seen += 1
                if seen == 1:
                    break
        return "\n".join(keep).rstrip()
    # a finished sentence or line (15+ characters) that was already written earlier: the model has started looping
    segs = re.split(r"(?<=[\u06d4.!?\u061f\n])", text)
    if len(segs) >= 2:
        done_len = len(text) - len(segs[-1])
        last = segs[-2]
        key = last.strip(" \n\u06d4.!?\u061f\u060c,")
        before = text[:done_len - len(last)]
        if len(key) >= 15 and key in before:
            return before.rstrip()
    n = len(text)
    for L in range(6, min(240, n // 3) + 1):
        seg = text[n - L:]
        if seg.strip() and text[n - 2 * L:n - L] == seg and text[n - 3 * L:n - 2 * L] == seg:
            return text[:n - 2 * L].rstrip()
    return None


def stream(name, prompt_text, max_new, temperature, top_p, rep):
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    class Halt(StoppingCriteria):
        stop = False

        def __call__(self, input_ids, scores, **kw):
            return self.stop

    tok, model = load(name)
    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    halt = Halt()
    kwargs = dict(**enc, streamer=streamer, max_new_tokens=int(max_new), repetition_penalty=float(rep),
                  eos_token_id=eos, pad_token_id=eos[-1], stopping_criteria=StoppingCriteriaList([halt]))
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        kwargs.update(do_sample=False)
    err = []

    def run():
        try:
            model.generate(**kwargs)
        except Exception as e:  # surface the error instead of leaving the streamer waiting forever
            err.append(e)
            streamer.end()

    t = threading.Thread(target=run, daemon=True)
    t0 = time.time()
    t.start()
    text = ""
    for piece in streamer:
        text += piece
        cut = loop_cut(text)
        if cut is not None:  # the model is repeating itself: keep the first copy and stop generating
            halt.stop = True
            yield cut, time.time() - t0
            break
        yield text, time.time() - t0
    t.join()
    if err:
        raise err[0]


NOT_CONFIGURED = ("⚠ PlanoraBot's weights are not connected yet. Paste the Hugging Face model id into "
                  "**Settings → Model source** and press **Load**, or restart with `--model <repo-id>`. "
                  "Meanwhile, open the **Evaluation Explorer** to read real answers from all five models.")


def friendly_error(e):
    if str(e) == "not-configured":
        return NOT_CONFIGURED
    return f"⚠ Could not load or run the model: {type(e).__name__}: {e}"


def respond(message, history, max_new, temperature, top_p, rep):
    history = list(history or [])
    if not message or not message.strip():
        yield history, ""
        return
    history += [{"role": "user", "content": message}, {"role": "assistant", "content": "*Thinking…*"}]
    yield history, ""
    if not MODELS[OURS]:
        rec = BY_PROMPT.get(message.strip())
        if rec and GENS["S2_final"].get(rec["id"]):
            history[-1]["content"] = GENS["S2_final"][rec["id"]] + "\n\n*(Recorded PlanoraBot answer from our evaluation run; connect the weights for live chat.)*"
        else:
            history[-1]["content"] = NOT_CONFIGURED
        yield history, ""
        return
    try:
        for text, _ in stream(OURS, chat_prompt(history[:-2], message), max_new, temperature, top_p, rep):
            history[-1]["content"] = text
            yield history, ""
    except Exception as e:  # show the problem in the chat instead of a red toast
        history[-1]["content"] = friendly_error(e)
        yield history, ""


def compare(message, max_new, temperature, top_p, rep):
    names = list(MODELS)
    outs, stats = ["" for _ in names], ["" for _ in names]
    if not message or not message.strip():
        yield (*outs, *stats)
        return
    for i, name in enumerate(names):
        outs[i] = "Loading model…"
        yield (*outs, *stats)
        try:
            el = 0.0
            for text, el in stream(name, chat_prompt([], message), max_new, temperature, top_p, rep):
                outs[i] = text
                yield (*outs, *stats)
            tok = load(name)[0]
            k = len(tok.encode(outs[i], add_special_tokens=False))
            stats[i] = f"{k} tokens · {el:.1f} s · {k / max(el, 1e-6):.1f} tokens/s"
        except Exception as e:
            outs[i] = friendly_error(e).replace("**", "").replace("`", "")
        yield (*outs, *stats)


PRELOAD = {"running": False}


def preload():
    """Load PlanoraBot's weights right after start-up so the first chat message does not wait for them."""
    if not MODELS[OURS]:
        return
    PRELOAD["running"] = True
    try:
        load(OURS)
        print("[PlanoraBot] model loaded and ready")
    except Exception as e:  # the chat will show the error if the user sends a message
        print(f"[PlanoraBot] background load failed: {type(e).__name__}: {e}")
    finally:
        PRELOAD["running"] = False


def set_model(path):
    path = (path or "").strip()
    MODELS[OURS] = path
    if not path:
        return status_html()
    try:
        load(OURS)
    except Exception as e:
        return ui.crumb(ui.status("warn", f"Load failed: {html.escape(type(e).__name__)}"))
    return status_html()


def status_html():
    path = MODELS[OURS]
    if not path:
        return ui.crumb(ui.status("warn", "Weights not connected · offline mode"))
    loaded = any(k[0] == OURS and k[1] == path for k in _cache)
    if not loaded and PRELOAD["running"]:
        label = html.escape(os.path.basename(path.rstrip("/\\")) or path)
        return ui.crumb(ui.status("", f"Loading model in the background… · {label}"))
    label = html.escape(os.path.basename(path.rstrip("/\\")) or path)
    return ui.crumb(ui.status("ok" if loaded else "", f"{'Ready' if loaded else 'Loads on first message'} · {label}"))


# ----------------------------------------------------------------------------- tokenizer lab
EXT_TOK = os.path.join(HERE, "assets", "extended_tokenizer.json")
QWEN_TOK = os.path.join(ROOT, "tokenizer_ext", "qwen2.5_tokenizer.json")
_toks = {}


def get_tok(kind):
    if kind not in _toks:
        from transformers import PreTrainedTokenizerFast
        _toks[kind] = PreTrainedTokenizerFast(tokenizer_file=EXT_TOK if kind == "ext" else QWEN_TOK)
    return _toks[kind]


def chips(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    out = []
    for i, t in enumerate(ids):
        piece = tok.decode([t])
        if "\ufffd" in piece:
            out.append(f'<span class="tchip tbyte" title="id {t}: part of a character">byte</span>')
            continue
        shown = html.escape(piece).replace(" ", "&middot;").replace("\n", "&#8629;")
        out.append(f'<span class="tchip{" alt" if i % 2 else ""}" title="id {t}">{shown}</span>')
    return len(ids), "".join(out)


def tokenize(text):
    if not text or not text.strip():
        return "", ""
    try:
        n0, h0 = chips(get_tok("qwen"), text)
        n1, h1 = chips(get_tok("ext"), text)
    except Exception as e:
        return f'<div class="tstat">Tokenizer unavailable: {html.escape(str(e))}</div>', ""
    words = max(1, len(text.split()))
    head = (f'<div class="tstat"><b>{n0}</b> tokens with Qwen2.5 ({n0 / words:.2f} per word) &nbsp;&rarr;&nbsp; '
            f'<b>{n1}</b> with the extended tokenizer ({n1 / words:.2f} per word): '
            f'<b>{(1 - n1 / max(1, n0)) * 100:.0f}% shorter</b></div>')
    return head, (f'<div class="tcol"><h4>Qwen2.5 tokenizer (used by PlanoraBot)</h4><div dir="auto">{h0}</div></div>'
                  f'<div class="tcol"><h4>Extended: Qwen2.5 + 8,800 Urdu tokens (ablation)</h4><div dir="auto">{h1}</div></div>')


# ----------------------------------------------------------------------------- UI
RECENT = ["قائداعظم محمد علی جناح کون تھے؟",
          "صحت مند زندگی گزارنے کے لیے پانچ مشورے دیں۔",
          "Translate into Urdu: Education is the key to a better future.",
          "social media کا بچوں کی پڑھائی پر کیا اثر پڑتا ہے؟",
          "Explain the greenhouse effect in simple words."]
# one ready-made prompt per evaluation category, so Urdu prompts can be tried without an Urdu keyboard
SUGGEST = [("✎  Urdu Q&A", "بلڈ پریشر زیادہ ہونے کی عام وجوہات کیا ہیں اور اس سے بچاؤ کے لیے کیا کرنا چاہیے؟"),
           ("?  English Q&A", "A train travels 180 km in 2.5 hours. What is its average speed? Show your working."),
           ("✉  Urdu letter", "اپنے دوست کو ایک مختصر خط لکھیں جس میں اسے اپنی سالگرہ کی تقریب میں مدعو کریں۔"),
           ("•  English list", "List five tips for giving a good presentation, as bullet points."),
           ("≣  Urdu summary", "درج ذیل خبر کا خلاصہ ایک جملے میں لکھیں: لاہور میں آج شدید بارش ہوئی جس سے کئی سڑکیں پانی میں ڈوب گئیں۔ "
                               "شہریوں کو دفاتر پہنچنے میں مشکلات کا سامنا کرنا پڑا۔ محکمہ موسمیات کے مطابق کل بھی بارش کا امکان ہے۔"),
           ("≣  English summary", "Summarize in one sentence: The city council approved a new plan to plant ten thousand trees over the "
                                  "next two years. Officials said the trees will reduce heat in summer and improve air quality. "
                                  "Residents can volunteer to help with planting on weekends."),
           ("⇄  English → Urdu", "Translate into Urdu: Education is the key to a better future."),
           ("⇄  Urdu → English", "انگریزی میں ترجمہ کریں: میں روزانہ صبح سکول جاتا ہوں۔"),
           ("≡  Urdu + English", "social media کا بچوں کی پڑھائی پر کیا اثر پڑتا ہے؟"),
           ("≡  Proverb (mixed)", "My grandmother says 'صبر کا پھل میٹھا ہوتا ہے'. What does this proverb mean?")]
PAGES = [("chat", "✦  AI Chat Helper", "⌘1"), ("compare", "⇆  Compare Models", "⌘2"),
         ("tokens", "▦  Tokenizer Lab", "⌘3"), ("explore", "◎  Evaluation Explorer", "⌘4")]

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono&'
        'family=Noto+Nastaliq+Urdu:wght@400;600&family=Noto+Naskh+Arabic:wght@400;600&display=swap" rel="stylesheet">'
        '<meta name="description" content="PlanoraBot: a bilingual Urdu and English assistant built from Qwen2.5-0.5B.">'
        '<link rel="icon" type="image/svg+xml" href="favicon.ico">')
FORCE_DARK = """() => {
  document.body.classList.add('dark'); document.documentElement.style.colorScheme = 'dark';
  // Gradio caps the page width (~768px to 1240px); use the whole screen instead
  const fullWidth = () => {
    [document.querySelector('.gradio-container'), document.querySelector('main.fillable')].forEach(el => {
      if (!el) return;
      el.style.setProperty('max-width', '100%', 'important');
      el.style.setProperty('margin-left', '0', 'important');
      el.style.setProperty('margin-right', '0', 'important');
      el.style.setProperty('padding-left', '0', 'important');
      el.style.setProperty('padding-right', '0', 'important');
    });
  };
  // In the chat view the page itself never scrolls: the chat box takes exactly the space that is left
  const fitChat = () => {
    const root = document.getElementById('pb-root'), main = document.getElementById('pb-main'),
          chat = document.getElementById('pb-chat'), box = document.getElementById('pb-input');
    if (!root || !root.classList.contains('pb-app-open') || !main || !chat || !box || !chat.offsetHeight) return;
    for (let i = 0; i < 3; i++) {
      const extra = box.getBoundingClientRect().bottom + 22 - main.getBoundingClientRect().bottom;
      if (Math.abs(extra) < 2) break;
      root.style.setProperty('--pb-chat-h', Math.max(180, Math.round(chat.getBoundingClientRect().height - extra)) + 'px');
    }
  };
  const sync = () => {
    const root = document.getElementById('pb-root'); if (!root) return setTimeout(sync, 100);
    fullWidth();
    const h = location.hash, app = h.startsWith('#chat'), res = h === '#results';
    root.classList.toggle('pb-app-open', app);
    root.classList.toggle('pb-res-open', res);
    document.documentElement.classList.toggle('pb-lock', app);
    if (app) { root.style.setProperty('--pb-chat-h', '400px'); requestAnimationFrame(fitChat); setTimeout(fitChat, 120); setTimeout(fitChat, 600); }
    if (app || res || h === '#home' || h === '') { const top = () => window.scrollTo({top: 0, behavior: 'instant'}); top(); requestAnimationFrame(top); setTimeout(top, 60); return; }
    const el = document.getElementById(h.slice(1)); if (el) setTimeout(() => el.scrollIntoView(), 30);
  };
  // ☰ button in the chat top bar: hide/show the sidebar (on small screens it slides in over the chat)
  document.addEventListener('click', e => {
    if (!e.target.closest('.pb-burger')) return;
    const root = document.getElementById('pb-root');
    root.classList.toggle(window.innerWidth <= 980 ? 'pb-side-open' : 'pb-side-closed');
    setTimeout(fitChat, 60);
  });
  window.addEventListener('hashchange', sync);
  window.addEventListener('resize', () => { fullWidth(); fitChat(); });
  document.addEventListener('click', e => {
    if (!e.target.closest('#pb-side button')) return;
    setTimeout(fitChat, 80);
    // on small screens the sidebar is an overlay: close it once a chat or page is picked
    if (window.innerWidth <= 980 && !e.target.closest('#pb-settings')) document.getElementById('pb-root').classList.remove('pb-side-open');
  });
  // results-page section links (#pb-table etc.) must not leave the results view
  document.addEventListener('click', e => {
    const a = e.target.closest('#pb-resview a[href^="#pb-"]'); if (!a) return;
    e.preventDefault(); const el = document.getElementById(a.getAttribute('href').slice(1)); if (el) el.scrollIntoView({behavior: 'smooth'});
  });
  sync();
}"""
CSS = open(os.path.join(HERE, "planora.css"), encoding="utf-8").read()


def make_theme():
    t = gr.themes.Base(primary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.neutral,
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"], radius_size="lg")
    vals = dict(body_background_fill="#050505", body_text_color="#f2f2f2", body_text_color_subdued="#9a9a9e",
                background_fill_primary="#0b0b0c", background_fill_secondary="#0e0e10", block_background_fill="transparent",
                block_border_color="rgba(255,255,255,0.08)", block_label_text_color="#a7a7ac", block_title_text_color="#e8e8ea",
                border_color_primary="rgba(255,255,255,0.10)", input_background_fill="#0f0f11", input_border_color="rgba(255,255,255,0.14)",
                color_accent="#ffffff", color_accent_soft="rgba(255,255,255,0.08)", link_text_color="#ffffff",
                button_primary_background_fill="#f2f2f3", button_primary_text_color="#0b0b0b",
                button_secondary_background_fill="#111113", button_secondary_text_color="#e8e8ea",
                slider_color="#ffffff", checkbox_label_background_fill="#111113", table_even_background_fill="#0e0e10",
                table_odd_background_fill="#0b0b0c", code_background_fill="#111113", shadow_drop="none", shadow_drop_lg="none")
    import inspect
    ok = set(inspect.signature(t.set).parameters)
    both = {**vals, **{k + "_dark": v for k, v in vals.items()}}
    return t.set(**{k: v for k, v in both.items() if k in ok})


N_RECENT = 8      # conversations listed in the sidebar
MAX_SAVED = 30    # conversations kept in the browser (localStorage)


def render_recent(convs, active):
    """Sidebar 'Recent chats': one button per saved conversation, newest first."""
    convs = convs or []
    btns = []
    for i in range(N_RECENT):
        if i < len(convs):
            c = convs[i]
            btns.append(gr.Button(value=short(c["title"], 28), visible=True,
                                  elem_classes=["pb-recent"] + (["active"] if c["id"] == active else [])))
        else:
            btns.append(gr.Button(visible=False))
    return btns + [gr.HTML(visible=not convs)]


def save_chat(messages, convs, cur):
    """Store the current conversation in the browser and move it to the top of the Recent list."""
    convs = list(convs or [])
    msgs = [{"role": m["role"], "content": m["content"]} for m in (messages or [])
            if isinstance(m, dict) and isinstance(m.get("content"), str)]
    if not any(m["role"] == "user" for m in msgs):
        return [convs, cur] + render_recent(convs, cur)
    if cur is None:
        import uuid
        cur = uuid.uuid4().hex[:10]
    title = next(m["content"] for m in msgs if m["role"] == "user").strip().replace("\n", " ")
    convs = [c for c in convs if c.get("id") != cur]
    convs.insert(0, {"id": cur, "title": title, "messages": msgs})
    convs = convs[:MAX_SAVED]
    return [convs, cur] + render_recent(convs, cur)


def build():
    theme = make_theme()
    blocks_kw = {"title": "PlanoraBot · Bilingual Urdu & English AI"}
    if GR_MAJOR < 6:
        blocks_kw.update(css=CSS, head=HEAD, theme=theme, js=FORCE_DARK)
    chat_kw = {"type": "messages"} if GR_MAJOR < 6 else {}

    with gr.Blocks(**blocks_kw) as demo:
        with gr.Column(elem_id="pb-root"):
            with gr.Column(elem_id="pb-landing"):
                gr.HTML(ui.hero() + ui.why() + ui.features() + ui.findings() + ui.built_with() + ui.footer(REPO_URL, model_url()))
            with gr.Column(elem_id="pb-resview"):
                gr.HTML((ui.results_page(RESULTS, JUDGE_LANG) if RESULTS else ui.findings()) + ui.footer(REPO_URL, model_url()))
            with gr.Column(elem_id="pb-appview"):
                with gr.Column(elem_id="pb-window"):
                    with gr.Row(elem_id="pb-body", equal_height=False):
                        with gr.Column(elem_id="pb-side", scale=0, min_width=232):
                            gr.HTML(ui.side_head())
                            new_chat = gr.Button("＋  New chat", elem_classes=["pb-newchat"], size="sm")
                            nav_btns = [gr.Button(f"{label}", elem_classes=["pb-nav-btn"] + (["active"] if i == 0 else []), size="sm")
                                        for i, (_, label, _) in enumerate(PAGES)]
                            gr.HTML(ui.side_label("Recent chats"))
                            recent_empty = gr.HTML('<div class="pb-recent-empty">Your conversations will show up here.</div>')
                            recent_btns = [gr.Button("", elem_classes=["pb-recent"], size="sm", visible=False) for _ in range(N_RECENT)]
                            with gr.Accordion("⚙  Settings", open=False, elem_id="pb-settings"):
                                gr.HTML('<div class="pb-set-group">Model</div>')
                                model_box = gr.Textbox(value=MODELS[OURS], show_label=False, elem_id="pb-model-box",
                                                       placeholder="Hugging Face id or local folder")
                                load_btn = gr.Button("Switch model", variant="primary", size="sm", elem_id="pb-load")
                                gr.HTML('<div class="pb-set-hint">PlanoraBot loads by itself when the app starts. '
                                        'Use this only to try a different model.</div>')
                                gr.HTML('<div class="pb-set-group">Generation</div>')
                                kw = {"show_reset_button": False} if "show_reset_button" in inspect.signature(gr.Slider.__init__).parameters else {}
                                max_new = gr.Slider(32, 768, value=320, step=16, label="Answer length (tokens)", elem_classes=["pb-sl"], **kw)
                                temperature = gr.Slider(0.0, 1.2, value=0.0, step=0.05, label="Creativity (temperature)", elem_classes=["pb-sl"], **kw)
                                top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p", elem_classes=["pb-sl"], **kw)
                                rep = gr.Slider(1.0, 1.5, value=1.1, step=0.01, label="Repetition penalty", elem_classes=["pb-sl"], **kw)
                            chats = gr.BrowserState([], storage_key="planorabot_chats", secret="planorabot-local-chat-history")
                            cur_chat = gr.State(None)
                        with gr.Column(elem_id="pb-main", scale=1):
                            crumb = gr.HTML(status_html())
                            with gr.Tabs(elem_id="pb-tabs", selected="chat") as tabs:
                                with gr.Tab("Chat", id="chat"):
                                    chatbot = gr.Chatbot(elem_id="pb-chat", height=520, show_label=False, placeholder=ui.empty_state(),
                                                         render_markdown=True, sanitize_html=False, **chat_kw)
                                    with gr.Row(elem_id="pb-suggest"):
                                        sug_btns = [gr.Button(lbl, size="sm", elem_classes=["pb-chip"]) for lbl, _ in SUGGEST]
                                    box = gr.Textbox(elem_id="pb-input", placeholder="Send a message to PlanoraBot · یہاں لکھیں",
                                                     show_label=False, lines=1, max_lines=6, submit_btn=True)
                                with gr.Tab("Compare", id="compare"):
                                    gr.HTML('<div class="pb-pane-title">One prompt, three models</div><div class="pb-pane-sub">'
                                            'PlanoraBot, the official Qwen2.5-0.5B-Instruct and the untouched base model answer the same '
                                            'prompt in turn. The two Qwen models download on first use (about 1 GB each).</div>')
                                    cbox = gr.Textbox(placeholder="Type one prompt for all three models", show_label=False, lines=2,
                                                      submit_btn=True)
                                    gr.Examples(RECENT, inputs=cbox, label="Try one")
                                    outs = []
                                    with gr.Row():
                                        for name in MODELS:
                                            with gr.Column(min_width=220):
                                                gr.HTML(f'<div class="pb-model-head{" ours" if name == OURS else ""}">{name}</div>')
                                                o = gr.Textbox(show_label=False, lines=12, max_lines=22, elem_classes="pb-out", rtl=False)
                                                s = gr.Markdown(elem_classes="pb-stat")
                                                outs.append((o, s))
                                with gr.Tab("Tokenizer", id="tokens"):
                                    gr.HTML('<div class="pb-pane-title">Tokenizer lab</div><div class="pb-pane-sub">Qwen splits a typical '
                                            'Urdu word into about 3 pieces. Our ablation added 8,800 Urdu tokens (1.4 pieces per word, '
                                            'text 2.2&times; shorter), but at a 20M-token budget it trained a worse model, so '
                                            'PlanoraBot keeps Qwen\'s tokenizer.</div>')
                                    tbox = gr.Textbox(value="پاکستان کی حکومت نے تعلیم اور صحت کے بجٹ میں اضافے کا اعلان کیا ہے۔",
                                                      label="Text", lines=3)
                                    tbtn = gr.Button("Tokenize", variant="primary", size="sm")
                                    tstat, tout = gr.HTML(), gr.HTML()
                                with gr.Tab("Explorer", id="explore"):
                                    gr.HTML('<div class="pb-pane-title">Evaluation explorer</div><div class="pb-pane-sub">All 150 '
                                            'evaluation prompts with the greedy answers of five models and the Claude Opus 5.6 judge\'s '
                                            'score and reasoning. Works offline, no weights needed.</div>')
                                    ex_dd = gr.Dropdown(EX_CHOICES, value=EX_CHOICES[3] if len(EX_CHOICES) > 3 else None,
                                                        label="Evaluation prompt", filterable=True)
                                    ex_out = gr.HTML(explore(EX_CHOICES[3]) if len(EX_CHOICES) > 3 else "")


        # ---- wiring
        page_ids = [p[0] for p in PAGES]

        def goto(i):
            def f():
                return [gr.Tabs(selected=page_ids[i])] + [
                    gr.Button(elem_classes=["pb-nav-btn"] + (["active"] if j == i else [])) for j in range(len(PAGES))]
            return f

        for i, b in enumerate(nav_btns):
            b.click(goto(i), None, [tabs] + nav_btns, queue=False)

        def use_prompt(p):
            def f():
                return [p, gr.Tabs(selected="chat")] + [
                    gr.Button(elem_classes=["pb-nav-btn"] + (["active"] if j == 0 else [])) for j in range(len(PAGES))]
            return f

        def to_chat():  # built on each call: creating components here at build time would render them on the page
            return [gr.Tabs(selected="chat")] + [
                gr.Button(elem_classes=["pb-nav-btn"] + (["active"] if j == 0 else [])) for j in range(len(PAGES))]
        recent_outs = recent_btns + [recent_empty]

        def open_chat(i):
            def f(convs):
                convs = convs or []
                if i >= len(convs):
                    return [gr.update(), gr.update(), None] + to_chat() + render_recent(convs, None)
                c = convs[i]
                return [c["messages"], "", c["id"]] + to_chat() + render_recent(convs, c["id"])
            return f

        for i, b in enumerate(recent_btns):
            b.click(open_chat(i), chats, [chatbot, box, cur_chat, tabs] + nav_btns + recent_outs, queue=False)
        new_chat.click(lambda convs: [[], "", None] + to_chat() + render_recent(convs, None), chats,
                       [chatbot, box, cur_chat, tabs] + nav_btns + recent_outs, queue=False)
        demo.load(lambda convs: render_recent(convs, None), chats, recent_outs, queue=False)
        demo.load(status_html, None, crumb, queue=False)
        for b, (_, p) in zip(sug_btns, SUGGEST):
            b.click(lambda p=p: p, None, box, queue=False)

        gen = [max_new, temperature, top_p, rep]
        box.submit(respond, [box, chatbot] + gen, [chatbot, box]).then(status_html, None, crumb).then(
            save_chat, [chatbot, chats, cur_chat], [chats, cur_chat] + recent_outs, queue=False)
        cbox.submit(compare, [cbox] + gen, [o for o, _ in outs] + [s for _, s in outs])
        tbtn.click(tokenize, tbox, [tstat, tout])
        demo.load(tokenize, tbox, [tstat, tout])
        ex_dd.change(explore, ex_dd, ex_out)
        load_btn.click(lambda: ui.crumb(ui.status("", "Loading weights…")), None, crumb, queue=False).then(
            set_model, model_box, crumb).then(status_html, None, crumb)
    return demo, theme


def warm_imports():
    """Import the transformers pieces once, on the main thread, before the server starts. transformers loads its
    submodules lazily, and two requests importing them at the same moment (e.g. chat + tokenizer lab on page load)
    can see a half-initialised module and fail with ImportError."""
    try:
        from huggingface_hub import hf_hub_download  # noqa: F401
        from transformers import (AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast,  # noqa: F401
                                  StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)
    except Exception as e:  # offline mode still works without transformers
        print(f"[PlanoraBot] transformers not available: {e}")


def main():
    ap = argparse.ArgumentParser(description="PlanoraBot web demo")
    ap.add_argument("--model", help="Hugging Face repo id or local folder of PlanoraBot's weights")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"))
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args()
    MODELS[OURS] = resolve_model_id(a.model)
    warm_imports()
    threading.Thread(target=preload, daemon=True).start()
    demo, theme = build()
    launch_kw = dict(server_name=a.host, server_port=a.port, share=a.share, show_api=False,
                     favicon_path=os.path.join(HERE, "assets", "favicon.svg"))
    if GR_MAJOR >= 6:
        launch_kw.update(css=CSS, head=HEAD, theme=theme, js=FORCE_DARK)
        launch_kw.pop("show_api", None)
    demo.queue(default_concurrency_limit=2).launch(**launch_kw)


if __name__ == "__main__":
    main()
