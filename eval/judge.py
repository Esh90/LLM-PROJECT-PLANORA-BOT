"""LLM-as-a-judge for the bilingual evaluation (runs locally; reads generations from the eval kernel).

Two protocols, both blind (the judge never sees model names):

  pointwise  For every (model, prompt) the judge scores the reply 1-10 on correctness, fluency in the
             expected language, instruction following and an overall score, and says whether the
             reply is in the expected language. Summarization and translation prompts include the
             human reference so the judge can check content.
  pairwise   For chosen model pairs the judge sees both replies and picks A, B or tie. Every pair is
             judged twice with the order swapped; a model wins a prompt only if it wins in both
             orders, and an inconsistent verdict counts as a tie (removes position bias).

Requests go through the Message Batches API (half price). The rubric is a fixed system prompt
marked for prompt caching. Output is constrained to a JSON schema. Judge: Claude Opus 5.6; the
fallback for requests that fail is Gemini (GEMINI_API_KEY), recorded per item.

Usage
  python eval/judge.py submit --gens eval/gens --prompts eval/prompts_eval.jsonl \
      --pointwise base instruct sft_direct sft_cpt final --pairs final:instruct sft_cpt:sft_direct final:sft_cpt
  python eval/judge.py collect      # waits for the batch, writes eval/judge/*.jsonl and summary.json

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import argparse
import json
import os
import random
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "judge", "batch_state.json")
MODEL = "claude-opus-5-6"


def load_env():
    path = os.path.join(os.path.dirname(HERE), ".env")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8-sig"):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


RUBRIC = """You are an expert bilingual evaluator of Urdu and English. You grade replies written by small
chat assistants. Judge only the reply; ignore which system produced it (you are not told).

Score each criterion from 1 (very poor) to 10 (excellent):
- correctness: factual accuracy, sound reasoning, and for summaries or translations, faithfulness to the
  source and reference (missing key content or invented facts lowers this score)
- fluency: grammatical, natural text in the expected language; for Urdu, correct script, spelling and
  idiom; repetition loops or broken text score low
- instruction_following: does the reply do what was asked (format, length, task)?
- overall: your overall judgement of how useful the reply is to the user

Also report language_match: true if the reply is written in the expected language (English technical
terms inside an Urdu reply are fine; a reply mostly in the wrong language is not). A reply in the wrong
language cannot score above 3 on instruction_following or overall. An empty reply scores 1 everywhere.

Keep the rationale to one or two sentences. Be strict and consistent: a 10 is a reply a careful human
expert would be fully satisfied with."""

PAIR_RUBRIC = """You are an expert bilingual evaluator of Urdu and English. You compare two replies (A and B)
written by small chat assistants to the same user request. Decide which reply is more useful to the user,
considering correctness, faithfulness to any source or reference, fluency in the expected language,
answering in the expected language, and following the instructions. Do not prefer a reply because it is
longer or because of its position. Answer "tie" only if the two are genuinely equally good or equally bad.
Keep the rationale to one or two sentences."""

POINT_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "correctness": {"type": "integer"},
        "fluency": {"type": "integer"},
        "instruction_following": {"type": "integer"},
        "overall": {"type": "integer"},
        "language_match": {"type": "boolean"},
    },
    "required": ["rationale", "correctness", "fluency", "instruction_following", "overall", "language_match"],
    "additionalProperties": False,
}
PAIR_SCHEMA = {
    "type": "object",
    "properties": {"rationale": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B", "tie"]}},
    "required": ["rationale", "winner"],
    "additionalProperties": False,
}
LANG = {"ur": "Urdu", "en": "English"}


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def request_text(p):
    parts = [f"Expected reply language: {LANG[p['expected_lang']]}", f"Task category: {p['category']}",
             f"User request:\n{p['prompt']}"]
    if p.get("reference"):
        parts.append(f"Human reference answer (for checking content, not wording):\n{p['reference']}")
    return "\n\n".join(parts)


def point_params(p, reply):
    content = request_text(p) + f"\n\nAssistant reply to grade:\n{reply or '(empty reply)'}"
    return MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=4000, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": POINT_SCHEMA}},
        system=[{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}])


def pair_params(p, a, b):
    content = (request_text(p) + f"\n\nReply A:\n{a or '(empty reply)'}\n\nReply B:\n{b or '(empty reply)'}")
    return MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=4000, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": PAIR_SCHEMA}},
        system=[{"type": "text", "text": PAIR_RUBRIC, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}])


def submit(a):
    client = anthropic.Anthropic()
    prompts = {p["id"]: p for p in read_jsonl(a.prompts)}
    gens = {m: {g["id"]: g["output"] for g in read_jsonl(os.path.join(a.gens, f"gen_{m}.jsonl"))}
            for m in set(a.pointwise) | {x for pair in a.pairs for x in pair.split(":")}}
    reqs, meta = [], {}
    for m in a.pointwise:
        for pid, p in prompts.items():
            cid = f"pt|{m}|{pid}"
            reqs.append(Request(custom_id=cid, params=point_params(p, gens[m].get(pid, ""))))
            meta[cid] = {"kind": "point", "model": m, "id": pid}
    for pair in a.pairs:
        x, y = pair.split(":")
        for pid, p in prompts.items():
            for order, (first, second) in enumerate([(x, y), (y, x)]):
                cid = f"pw|{x}|{y}|{pid}|{order}"
                reqs.append(Request(custom_id=cid, params=pair_params(p, gens[first].get(pid, ""), gens[second].get(pid, ""))))
                meta[cid] = {"kind": "pair", "x": x, "y": y, "id": pid, "first": first}
    # custom_id is limited to 64 characters, letters, digits, _ and -: keep a mapping
    short = {f"r{i:05d}": cid for i, cid in enumerate(meta)}
    rev = {v: k for k, v in short.items()}
    for r in reqs:
        r["custom_id"] = rev[r["custom_id"]]
    batch = client.messages.batches.create(requests=reqs)
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump({"batch_id": batch.id, "short": short, "meta": meta, "prompts": a.prompts, "gens": a.gens},
              open(STATE, "w"), indent=1)
    print(f"submitted batch {batch.id} with {len(reqs)} requests")


def parse_json_reply(msg):
    if msg.stop_reason != "end_turn":
        return None
    text = next((b.text for b in reversed(msg.content) if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def gemini_judge(system, content, schema):
    """Fallback for items the batch could not score."""
    import urllib.request
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"parts": [{"text": content}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": {
                k: v for k, v in schema.items() if k != "additionalProperties"}}}
    req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
                                 data=json.dumps(body).encode(), headers={"x-goog-api-key": key, "content-type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=120).read())
        return json.loads(out["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        return None


def collect(a):
    client = anthropic.Anthropic()
    st = json.load(open(STATE))
    while True:
        b = client.messages.batches.retrieve(st["batch_id"])
        if b.processing_status == "ended":
            break
        print(f"batch {b.processing_status}: {b.request_counts.processing} processing, "
              f"{b.request_counts.succeeded} done", flush=True)
        time.sleep(60)
    results, usage = {}, {"input": 0, "cache_read": 0, "output": 0}
    for r in client.messages.batches.results(st["batch_id"]):
        cid = st["short"][r.custom_id]
        if r.result.type == "succeeded":
            msg = r.result.message
            results[cid] = {"judge": MODEL, "verdict": parse_json_reply(msg)}
            usage["input"] += msg.usage.input_tokens
            usage["cache_read"] += msg.usage.cache_read_input_tokens or 0
            usage["output"] += msg.usage.output_tokens
        else:
            results[cid] = {"judge": MODEL, "verdict": None, "error": r.result.type}

    prompts = {p["id"]: p for p in read_jsonl(st["prompts"])}
    gens_cache = {}

    def gen(m, pid):
        if m not in gens_cache:
            gens_cache[m] = {g["id"]: g["output"] for g in read_jsonl(os.path.join(st["gens"], f"gen_{m}.jsonl"))}
        return gens_cache[m].get(pid, "")

    retried = 0
    for cid, res in results.items():
        if res["verdict"] is not None:
            continue
        m = st["meta"][cid]
        p = prompts[m["id"]]
        if m["kind"] == "point":
            v = gemini_judge(RUBRIC, request_text(p) + f"\n\nAssistant reply to grade:\n{gen(m['model'], m['id'])}", POINT_SCHEMA)
        else:
            other = m["y"] if m["first"] == m["x"] else m["x"]
            v = gemini_judge(PAIR_RUBRIC, request_text(p) + f"\n\nReply A:\n{gen(m['first'], m['id'])}\n\nReply B:\n{gen(other, m['id'])}", PAIR_SCHEMA)
        if v is not None:
            res.update({"judge": "gemini-3.5-flash", "verdict": v})
            retried += 1

    out_dir = os.path.join(HERE, "judge")
    with open(os.path.join(out_dir, "verdicts.jsonl"), "w", encoding="utf-8") as f:
        for cid, res in results.items():
            f.write(json.dumps({"custom_id": cid, **st["meta"][cid], **res}, ensure_ascii=False) + "\n")
    summary = summarize(results, st["meta"], prompts)
    summary["usage_tokens"] = usage
    summary["fallback_judged"] = retried
    summary["unscored"] = sum(1 for r in results.values() if r["verdict"] is None)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def summarize(results, meta, prompts):
    import statistics as stats
    point, pair = {}, {}
    for cid, res in results.items():
        m, v = meta[cid], res["verdict"]
        if v is None:
            continue
        cat = prompts[m["id"]]["category"]
        if m["kind"] == "point":
            point.setdefault(m["model"], []).append((cat, v))
        else:
            key = f"{m['x']} vs {m['y']}"
            winner = v["winner"]
            if winner != "tie":
                winner = m["first"] if winner == "A" else (m["y"] if m["first"] == m["x"] else m["x"])
            pair.setdefault(key, {}).setdefault(m["id"], []).append(winner)
    out = {"pointwise": {}, "pairwise": {}}
    rng = random.Random(0)
    for model, rows in point.items():
        overall = [v["overall"] for _, v in rows]
        boots = sorted(stats.mean(rng.choices(overall, k=len(overall))) for _ in range(2000))
        by_cat = {}
        for cat, v in rows:
            by_cat.setdefault(cat, []).append(v["overall"])
        out["pointwise"][model] = {
            "n": len(rows), "overall": round(stats.mean(overall), 3),
            "overall_ci95": [round(boots[50], 3), round(boots[1949], 3)],
            "correctness": round(stats.mean(v["correctness"] for _, v in rows), 3),
            "fluency": round(stats.mean(v["fluency"] for _, v in rows), 3),
            "instruction_following": round(stats.mean(v["instruction_following"] for _, v in rows), 3),
            "language_match": round(stats.mean(1.0 if v["language_match"] else 0.0 for _, v in rows), 3),
            "by_category": {c: round(stats.mean(s), 2) for c, s in sorted(by_cat.items())},
        }
    for key, per_prompt in pair.items():
        x, y = key.split(" vs ")
        wins = {x: 0, y: 0, "tie": 0}
        for verdicts in per_prompt.values():
            if len(verdicts) == 2 and verdicts[0] == verdicts[1] and verdicts[0] != "tie":
                wins[verdicts[0]] += 1
            else:
                wins["tie"] += 1
        n = sum(wins.values())
        out["pairwise"][key] = {"n": n, f"{x}_wins": wins[x], f"{y}_wins": wins[y], "ties_or_inconsistent": wins["tie"],
                                f"{x}_win_rate": round(wins[x] / n, 3), f"{y}_win_rate": round(wins[y] / n, 3)}
    return out


def main():
    load_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--gens", required=True)
    s.add_argument("--prompts", required=True)
    s.add_argument("--pointwise", nargs="*", default=[])
    s.add_argument("--pairs", nargs="*", default=[])
    sub.add_parser("collect")
    a = ap.parse_args()
    submit(a) if a.cmd == "submit" else collect(a)


if __name__ == "__main__":
    main()
