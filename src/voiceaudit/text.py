"""Text normalisation, spoken-digit decoding and noisy-channel token correction.

ASR output is a *noisy channel*: words are substituted, dropped or mangled and digits are
spoken ("four one one ..."). Detectors therefore never see raw transcripts; they see a
canonical view produced here.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

_TRANSLATE = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                            "\u2013": "-", "\u2014": "-"})
_WS = re.compile(r"\s+")
_WORD = re.compile(r"[a-z']+")

DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
               "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_DW = "|".join(sorted(DIGIT_WORDS, key=len, reverse=True))
_MULT = re.compile(rf"\b(double|triple)\s+({_DW})\b")
_SINGLE = re.compile(rf"\b({_DW})\b")
_GLUE = re.compile(r"(?<=\d)[ \-.]+(?=\d)")
_DIGIT_HINT = re.compile(rf"\d|\b(?:{_DW})\b")
_SPOKEN_RUN = re.compile(rf"\b(?:(?:{_DW}|double|triple)\b[\s\-,.]*){{2,}}")
_DIGIT = re.compile(r"\d")


def norm_text(s: str) -> str:
    return _WS.sub(" ", s.translate(_TRANSLATE).lower()).strip()


def spoken_digits(text: str) -> str:
    """'card four one one one' -> 'card 4111'. Also glues '4111 1111-1111' groups."""
    if not _DIGIT_HINT.search(text):
        return text
    s = _MULT.sub(lambda m: DIGIT_WORDS[m.group(2)] * (2 if m.group(1) == "double" else 3), text)
    s = _SINGLE.sub(lambda m: DIGIT_WORDS[m.group(1)], s)
    return _GLUE.sub("", s)


def mask_digits(s: str) -> str:
    """Remove every digit and every run of spoken digits. Idempotent."""
    return _SPOKEN_RUN.sub("# ", _DIGIT.sub("#", s))


def luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = ord(ch) - 48
        if i & 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def near(a: str, b: str) -> bool:
    """Optimal-string-alignment distance <= 1 (substitution, insertion, deletion, transposition)."""
    la, lb = len(a), len(b)
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) <= 1:
            return True
        return (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]])
    if abs(la - lb) != 1:
        return False
    if la > lb:
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


_SUFFIXES = frozenset({"s", "d", "es", "ed"})


class NullCorrector:
    """Identity corrector, used for the ablation study."""

    def correct(self, text: str) -> str:
        return text


class Corrector:
    """Snaps ASR-mangled tokens onto the policy vocabulary (edit distance <= 1).

    Guards against over-correction: only tokens of >= MIN_TOKEN letters are touched, the
    vocabulary only contains >= MIN_LEN words, and the first or last letter must agree.
    """

    MIN_LEN = 6        # vocabulary words must be at least this long
    MIN_TOKEN = 5      # transcript tokens eligible for correction (a 1-char deletion of a 6-letter word)
    MEMO_CAP = 100_000

    def __init__(self, vocab: Iterable[str], protected: Iterable[str] = (), short_vocab: Iterable[str] = ()):
        self.vocab = frozenset(w for w in vocab if len(w) >= self.MIN_LEN)
        self.protected = frozenset(protected)   # common words that sit 1 edit from a vocab word
        # Critical 5-letter words (negators, "agent", "human"...). Corrected only on a same-length
        # edit that keeps the first letter, which is the strictest rule that still helps.
        self.short = tuple(sorted(w for w in short_vocab if len(w) == 5))
        self._buckets: dict[int, list[str]] = defaultdict(list)
        for w in sorted(self.vocab):
            self._buckets[len(w)].append(w)
        self._memo: dict[str, str] = {}

    def fix_token(self, tok: str) -> str:
        hit = self._memo.get(tok)
        if hit is not None:
            return hit
        out = tok
        if (len(tok) >= self.MIN_TOKEN and tok not in self.vocab and tok not in self.protected
                and tok not in self.short):
            for length in (len(tok), len(tok) - 1, len(tok) + 1):
                for w in self._buckets.get(length, ()):
                    if (w[0] == tok[0] or w[-1] == tok[-1]) and near(tok, w):
                        if tok.startswith(w) and tok[len(w):] in _SUFFIXES:
                            continue      # a legitimate inflection ("balances"), not a typo
                        out = w
                        break
                if out != tok:
                    break
        if out == tok and len(tok) in (4, 5) and tok not in self.protected and tok not in self.short:
            for w in self.short:
                if w[0] == tok[0] and near(tok, w):
                    out = w
                    break
        if len(self._memo) >= self.MEMO_CAP:
            self._memo.clear()
        self._memo[tok] = out
        return out

    def correct(self, text: str) -> str:
        return _WORD.sub(lambda m: self.fix_token(m.group()), text)
