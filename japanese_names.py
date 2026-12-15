"""Japanese-name rule: reads romanized Japanese names the way an English narrator does
("Kaede" = kah-AY-day, not "keed"). Same rule as the app (JapaneseNames.kt)."""
import re, sys

ONSETS = {"ky": "kj", "gy": "ɡj", "sh": "ʃ", "ch": "ʧ", "ny": "nj", "hy": "hj", "my": "mj", "ry": "ɹj",
          "by": "bj", "py": "pj", "ts": "ts", "j": "ʤ", "k": "k", "g": "ɡ", "s": "s", "z": "z", "t": "t",
          "d": "d", "n": "n", "h": "h", "b": "b", "p": "p", "m": "m", "y": "j", "r": "ɹ", "w": "w", "f": "f", "": ""}
# Hepburn never writes these; English words often do, so they rule a word out.
BAD = {"si", "ti", "tu", "hu", "zi", "di", "du", "wi", "we", "wu", "wo", "yi", "ye", "fa", "fi", "fe", "fo"}
# Hepburn limits: palatal onsets (ky, sh, ch, j ...) only before a, u, o (i is written plain: ki, shi).
PAL = {"ky", "gy", "ny", "hy", "my", "ry", "by", "py"}
LONG = {"ou": "o", "oo": "o", "uu": "u", "aa": "a", "ii": "i", "ei": "ei", "ai": "ai"}
MACRON = str.maketrans({"ō": "ou", "ū": "uu", "ā": "aa", "ē": "ee", "ī": "ii"})
SYL = re.compile(r"(ky|gy|sh|ch|ny|hy|my|ry|by|py|ts|j|k|g|s|z|t|d|n|h|b|p|m|y|r|w|f|)(ou|oo|uu|aa|ii|ei|ai|ee|[aiueo])(n(?![aiueoy])|)")


def parse(w):
    """List of (onset, vowel, coda) or None if the word is not clean Hepburn."""
    w = w.translate(MACRON)
    out, i = [], 0
    while i < len(w):
        # a doubled consonant (kk, ss, tt, pp, tch) closes the syllable before it
        if out and i + 1 < len(w) and w[i] == w[i + 1] and w[i] in "kstpgdbz" or w.startswith("tch", i):
            if not out or out[-1][2]: return None
            out[-1] = (out[-1][0], out[-1][1], "q"); i += 1; continue
        m = SYL.match(w, i)
        if not m: return None
        o, v, c = m.groups()
        if o + v[0] in BAD or o in PAL and v[0] in "ie" or o in ("sh", "ch", "j") and v[0] == "e": return None
        if v == "ee" and o == "": return None
        out.append((o, v, c)); i = m.end()
    return out


STRONG = re.compile(r"tsu|shi|chi|fu|ji|zu|ky|gy|ny|hy|ry|by|py|my|ou|uu|oo|ae|ao|oe|ue|ui|ai")
ROMANCE = re.compile(r"ia|io|ie|ea|eo|nn")


def japanese_enough(w, syl):
    """Most English, French and Spanish names also spell out as Hepburn; these tests keep them out.
    A name passes with a clearly Japanese piece (tsu, shi, ky, ou, ae...), or with at least three
    plain open syllables without an e (Nakamura, Tanaka; not Teresa)."""
    if w.endswith("n") or ROMANCE.search(w) or len(syl) < 2: return False
    strong = bool(STRONG.search(w))
    if w.endswith("e") and not (len(syl) >= 3 and (strong or w.endswith("suke"))): return False
    if strong: return True
    return len(syl) >= 3 and all(c == "" for *_, c in syl) and not re.search(r"[aiueo]{2}", w) and "e" not in w


def romaji(word):
    """Phonemes, or None when the rule does not apply."""
    base, suf = word, ""
    for s in ("'s", "’s"):
        if word.endswith(s): base, suf = word[:-2], "z"
    if len(base) < 3 or not base[0].isupper() or not base[1:].islower() or not base.isalpha(): return None
    low = base.lower().translate(MACRON)
    syl = parse(low)
    if not syl or not japanese_enough(low, syl): return None
    morae = sum(2 if len(v) == 2 else 1 for _, v, _ in syl) + sum(1 for *_, c in syl if c)
    if morae < 2: return None
    n = len(syl); primary = max(0, n - 2); second = 0 if primary >= 2 else -1
    ps = []
    for k, (o, v, c) in enumerate(syl):
        closed = bool(c)
        v = LONG.get(v, v)
        if v == "ee": v = "ei"
        stressed = k in (primary, second)
        vow = {"a": "ɑ" if stressed or closed or (k + 1 < n and syl[k + 1][0] == "") else "ə", "i": "ɪ" if closed else "i", "u": "u",
               "e": "ɛ" if closed or (k == 0 and o == "") else "A", "o": "O", "ai": "I", "ei": "A"}[v]
        if k == primary and n > 1: ps.append("ˈ")
        elif k == second: ps.append("ˌ")
        ps.append(ONSETS[o] + vow)
        if c == "n": ps.append("n")
    p = "".join(ps)
    if n == 1: p = "ˈ" + p
    return p + suf


if __name__ == "__main__":
    for w in sys.argv[1:]: print(w, romaji(w))
