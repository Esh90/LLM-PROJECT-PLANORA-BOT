"""Extend Qwen2.5's tokenizer with frequent Urdu words, as proper BPE merges.

Why merges and not tokenizer.add_tokens(): "added tokens" are matched as raw strings before the
BPE model runs, so an added word would also fire inside longer words and around spaces. Appending
merges keeps the tokenizer an ordinary byte-level BPE: the new merges have the lowest priority,
so they only act after all of Qwen's own merges, and the tokenizer stays lossless.

How words are chosen
  * Candidates are whole-word pre-tokens from our Assignment 1 training counts (train.txt only,
    so the test split stays unseen): an optional leading space followed by Arabic-script letters,
    with no combining marks (Qwen's pre-tokenizer splits words at diacritics anyway).
  * Each candidate is scored by the tokens it saves: count * (Qwen pieces - 1).
  * For a chosen word with Qwen pieces p1 .. pk we append the merges p1+p2, (p1p2)+p3, ... so the
    final merge produces the whole word. Intermediate strings shared by several words (common
    prefixes) are created once.

Token ids: the tokenizers library always places special tokens directly after the BPE
vocabulary, whatever ids the JSON gives them. So new tokens take the ids right after Qwen's BPE
vocabulary and Qwen's special tokens move after ours, in the same order. The model-init step
copies every existing token's trained embedding row to its new id, matching rows by token string.

Usage
  python build_extended_tokenizer.py --sizes 2000 5000 10000 15000 20000   # compression curve
  python build_extended_tokenizer.py --words 5000 --out extended_5k          # build one tokenizer

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
"""

import argparse
import copy
import json
import os
import pickle

import regex
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN_JSON = os.path.join(HERE, "qwen2.5_tokenizer.json")
WORDCOUNTS = "F:/LLM-Assignment1/tokenizer/urdu_bpe_50k.merges.wordcounts.pkl"
TEST_TXT = "F:/LLM-Assignment1/data/final/test.txt"

_CANDIDATE = regex.compile(r"^ ?[\p{Script=Arabic}&&\p{L}]{2,}$", flags=regex.V1)


def ranked_candidates(qwen, min_count=50):
    with open(WORDCOUNTS, "rb") as f:
        counts = pickle.load(f)
    scored = []
    for word, c in counts.items():
        if c < min_count or not _CANDIDATE.match(word):
            continue
        pieces = qwen.encode(word, add_special_tokens=False).tokens
        if len(pieces) < 2:
            continue
        scored.append((c * (len(pieces) - 1), word, pieces, c))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def extend(base_json, chosen):
    """Return (tokenizer.json dict with the merge chains appended, list of new tokens)."""
    tj = copy.deepcopy(base_json)
    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    existing = set(merges)
    next_id = len(vocab)
    new_tokens = []
    for _, word, pieces, _ in chosen:
        cur = pieces[0]
        for p in pieces[1:]:
            pair = f"{cur} {p}"
            cur = cur + p
            if pair not in existing:
                merges.append(pair)
                existing.add(pair)
            if cur not in vocab:
                vocab[cur] = next_id
                new_tokens.append((next_id, cur, pair))
                next_id += 1
    for i, t in enumerate(sorted(tj["added_tokens"], key=lambda t: t["id"])):
        t["id"] = next_id + i
    return tj, new_tokens


def tokens_per_word(tok, docs):
    words = sum(len(d.split()) for d in docs)
    toks = sum(len(tok.encode(d, add_special_tokens=False).ids) for d in docs)
    return toks / words, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[])
    ap.add_argument("--words", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "extended"))
    ap.add_argument("--eval-docs", type=int, default=600)
    args = ap.parse_args()

    with open(QWEN_JSON, encoding="utf-8") as f:
        base_json = json.load(f)
    qwen = Tokenizer.from_str(json.dumps(base_json))
    ranked = ranked_candidates(qwen)
    print(f"{len(ranked):,} candidate words (count >= 50, split by Qwen into 2+ pieces)")

    with open(TEST_TXT, encoding="utf-8") as f:
        docs = [d for d in f.read().split("<|endoftext|>") if d.strip()][: args.eval_docs]
    base_tpw, base_toks = tokens_per_word(qwen, docs)
    print(f"original Qwen: {base_tpw:.3f} tokens/word on {len(docs)} held-out test documents")

    curve = [{"words": 0, "new_vocab": 0, "tokens_per_word": round(base_tpw, 3), "length_ratio": 1.0}]
    for k in args.sizes:
        tj, new = extend(base_json, ranked[:k])
        tok = Tokenizer.from_str(json.dumps(tj))
        tpw, toks = tokens_per_word(tok, docs)
        row = {"words": k, "new_vocab": len(new), "tokens_per_word": round(tpw, 3),
               "length_ratio": round(toks / base_toks, 3)}
        curve.append(row)
        print(row, flush=True)
    if args.sizes:
        with open(os.path.join(HERE, "compression_curve.json"), "w") as f:
            json.dump(curve, f, indent=1)

    if args.words:
        tj, new = extend(base_json, ranked[: args.words])
        tok = Tokenizer.from_str(json.dumps(tj))
        # lossless on held-out text, and every special token decodes to itself at its new id
        for d in docs[:200]:
            assert tok.decode(tok.encode(d, add_special_tokens=False).ids) == d
        for t in tj["added_tokens"]:
            assert tok.id_to_token(t["id"]) == t["content"], t
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(tj, f, ensure_ascii=False)
        with open(os.path.join(args.out, "new_tokens.tsv"), "w", encoding="utf-8") as f:
            f.write("id\ttoken_bytelevel\tmerge\n")
            for i, t, pair in new:
                f.write(f"{i}\t{t}\t{pair}\n")
        tpw, _ = tokens_per_word(tok, docs)
        print(f"built: {args.words} words -> {len(new)} new vocabulary entries, "
              f"vocab {tok.get_vocab_size():,}, {tpw:.3f} tokens/word")


if __name__ == "__main__":
    main()
