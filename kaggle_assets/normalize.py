"""Urdu text normaliser for the corpus.

normalize(text) is applied once to every document during cleaning. The tokenizer never calls it,
so the tokenizer stays lossless on any input and normalisation can be changed independently.

Steps, in the order they run:
  1. Line endings: CRLF and lone CR become LF; U+2028 and U+2029 become LF.
  2. Arabic presentation forms (U+FB50..U+FDCF, U+FE70..U+FEFE) are mapped back to the base
     letters with their compatibility decomposition. The honorific ligatures in U+FDF0..U+FDFF
     (for example U+FDFA, the salawat sign) are kept, because they stand for a whole phrase and
     expanding them would invent text that the writer did not type.
  3. One character table that does all single-character work:
       Arabic yeh U+064A and alef maksura U+0649   -> Urdu yeh U+06CC
       Arabic kaf U+0643                          -> Urdu kaf U+06A9
       Arabic heh U+0647 and ae U+06D5            -> gol heh U+06C1
       heh with yeh above U+06C0                  -> gol heh with hamza U+06C2
       Arabic-Indic and Extended Arabic-Indic digits -> ASCII 0..9
       Arabic percent, decimal and thousands signs   -> % . ,
       tatweel, ZWJ, direction marks and controls, BOM, soft hyphen, word joiner -> removed
       C0 control characters other than tab and newline -> removed
       NBSP, the U+2000 block spaces, narrow NBSP, ideographic space, tab -> plain space
       ZWSP U+200B -> ZWNJ U+200C (step 6 decides whether it stays)
     U+06C1 (gol heh) and U+06BE (do-chashmi heh) are different letters and are left alone.
  4. NFC. This composes alef + madda into U+0622, waw + hamza into U+0624, bari yeh + hamza into
     U+06D3, gol heh + hamza into U+06C2, and puts stacked diacritics into canonical order so
     the same vowelled word always has one spelling. Diacritics themselves are kept.
  5. Urdu yeh followed by combining hamza becomes U+0626. NFC cannot do this one because there is
     no precomposed form of U+06CC + U+0654, and step 3 turned Arabic yeh into Urdu yeh first.
  6. ZWNJ is kept only when it sits between two Arabic-script letters (marks allowed in between).
     Inside a word like U+062E U+0648 U+0634 ZWNJ U+0642 ... it stops the letters joining
     without adding a visible space, so it carries meaning and removing it would merge two
     words into one glyph run. Anywhere else (next to spaces, Latin text, line edges) it does
     nothing visible and is dropped. Runs of ZWNJ collapse to one.
  7. Whitespace: runs of spaces collapse to one space, spaces at line edges are removed, and
     three or more newlines collapse to a single blank line. The whole text is stripped.

Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417, Assignment 1.
"""

import unicodedata

import regex

ZWNJ = "\u200c"


def _build_presentation_table():
    table = {}
    ranges = [(0xFB50, 0xFDCF), (0xFDF0, 0xFDFF), (0xFE70, 0xFEFE)]
    for lo, hi in ranges:
        for cp in range(lo, hi + 1):
            if 0xFDF0 <= cp <= 0xFDFF:
                continue  # honorific ligatures stay as they are
            ch = chr(cp)
            base = unicodedata.normalize("NFKC", ch)
            if base != ch:
                # isolated harakat forms decompose to "space + mark"; keep only the mark
                table[cp] = base.lstrip(" ")
    return table


def _build_char_table():
    table = {
        0x064A: "\u06cc",  # Arabic yeh
        0x0649: "\u06cc",  # alef maksura
        0x0643: "\u06a9",  # Arabic kaf
        0x0647: "\u06c1",  # Arabic heh
        0x06D5: "\u06c1",  # ae, sometimes typed for final heh
        0x06C0: "\u06c2",  # heh with yeh above, typed for izafat heh
        0x066A: "%",
        0x066B: ".",
        0x066C: ",",
        0x200B: ZWNJ,
    }
    for i in range(10):
        table[0x0660 + i] = str(i)
        table[0x06F0 + i] = str(i)

    remove = [0x0640, 0x200D, 0x200E, 0x200F, 0x061C, 0xFEFF, 0x00AD, 0x2060, 0x180E]
    remove += list(range(0x202A, 0x202F))  # LRE, RLE, PDF, LRO, RLO
    remove += list(range(0x2066, 0x206A))  # LRI, RLI, FSI, PDI
    remove += [c for c in range(0x00, 0x20) if c not in (0x09, 0x0A)]
    remove += [0x7F]
    for cp in remove:
        table[cp] = None

    spaces = [0x09, 0x0B, 0x0C, 0x00A0, 0x1680, 0x202F, 0x205F, 0x3000]
    spaces += list(range(0x2000, 0x200B))
    for cp in spaces:
        table[cp] = " "
    return table


_PRESENTATION = _build_presentation_table()
_CHARS = _build_char_table()

_NEWLINES = regex.compile(r"\r\n?|[\u2028\u2029]")
_YEH_HAMZA = regex.compile("\u06cc\u0654")
_ARABIC_LETTER = r"[\p{Script=Arabic}&&[\p{L}\p{M}]]"
_ZWNJ_RUN = regex.compile(f"{ZWNJ}{{2,}}")
_ZWNJ_STRAY = regex.compile(
    rf"(?<!{_ARABIC_LETTER}){ZWNJ}|{ZWNJ}(?!{_ARABIC_LETTER})", flags=regex.V1
)
_SPACES = regex.compile(r" {2,}")
_LINE_EDGE = regex.compile(r" *\n *")
_BLANK_LINES = regex.compile(r"\n{3,}")


def normalize(text: str) -> str:
    if not text:
        return ""
    text = _NEWLINES.sub("\n", text)
    text = text.translate(_PRESENTATION)
    text = text.translate(_CHARS)
    text = unicodedata.normalize("NFC", text)
    text = _YEH_HAMZA.sub("\u0626", text)
    if ZWNJ in text:
        text = _ZWNJ_RUN.sub(ZWNJ, text)
        text = _ZWNJ_STRAY.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _LINE_EDGE.sub("\n", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin.buffer.read().decode("utf-8").splitlines():
        print(normalize(line))
