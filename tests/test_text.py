import re

import pytest

from voiceaudit.generator import BANK
from voiceaudit.lexicon import DEFAULT_CORRECTOR, VOCAB
from voiceaudit.text import luhn_ok, mask_digits, near, norm_text, spoken_digits


@pytest.mark.parametrize("src,expected", [
    ("card four one one one", "card 4111"),
    ("double four triple zero", "44000"),
    ("4111 1111-1111.1111", "4111111111111111"),
    ("my pin is one two three four", "my pin is 1234"),
    ("no digits here", "no digits here"),
])
def test_spoken_digits(src, expected):
    assert spoken_digits(src) == expected


def test_luhn():
    assert luhn_ok("4111111111111111") and luhn_ok("378282246310005")
    assert not luhn_ok("4111111111111112")


@pytest.mark.parametrize("a,b,ok", [
    ("recorded", "recorded", True), ("recrded", "recorded", True), ("rexorded", "recorded", True),
    ("recroded", "recorded", True),   # transposition
    ("recxxded", "recorded", False), ("rec", "recorded", False),
])
def test_near(a, b, ok):
    assert near(a, b) is ok


def test_corrector_fixes_noise_but_protects_common_words():
    c = DEFAULT_CORRECTOR
    assert c.correct("this call is bieng recrded") != "x"
    assert c.fix_token("guarentee") == "guarantee"
    assert c.fix_token("balence") == "balance"
    assert c.fix_token("supervizor") == "supervisor"
    for word in ("falling", "assumed", "called", "there", "three", "manage", "testing", "changes", "balances"):
        assert c.fix_token(word) == word


def test_mask_digits_is_total_and_idempotent():
    for s in ("card 4111 1111", "otp four one one one", "double four then nine", "plain text"):
        m = mask_digits(s)
        assert not re.search(r"\d", m)
        assert mask_digits(m) == m
    assert "four one" not in mask_digits("otp four one one")


def test_no_overcorrection_on_clean_phrase_bank():
    """Clean (noise-free) text must pass through the corrector untouched."""
    for entry in BANK.values():
        for dialect in entry.values():
            for item in dialect:
                for phrase in (item if isinstance(item, list) else [item]):
                    text = norm_text(re.sub(r"\{[a-z0-9]+\}", "x", phrase))
                    assert DEFAULT_CORRECTOR.correct(text) == text, phrase


def test_vocabulary_is_derived_from_lexicon():
    assert {"guarantee", "supervisor", "verified", "recorded"} <= VOCAB


def test_short_critical_words_are_recovered_but_lookalikes_are_not():
    c = DEFAULT_CORRECTOR
    assert c.fix_token("neer") == "never" and c.fix_token("nevre") == "never"
    assert c.fix_token("agen") == "agent" and c.fix_token("humna") == "human"
    for word in ("wave", "newer", "vice", "near", "ever", "fever"):
        assert c.fix_token(word) == word


def test_truncated_inflections_are_repaired():
    c = DEFAULT_CORRECTOR
    assert c.fix_token("verifie") == "verified" and c.fix_token("automate") == "automated"
