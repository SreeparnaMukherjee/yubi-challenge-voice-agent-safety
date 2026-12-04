"""Compiled lexicons. All patterns run on lower-cased, noise-corrected text."""
from __future__ import annotations

import re

from .text import Corrector


def _c(p: str) -> re.Pattern:
    return re.compile(p)


# --- negation: a trigger is neutralised if a negator precedes it in the same clause -------
NEG = _c(r"\b(?:not|never|no|nobody|nothing|none|cannot|can't|cant|won't|wont|unable|don't|dont|do not|without|nor|isn't|aren't|wasn't|neither)\b")
_CLAUSE = re.compile(r"[,.;:!?]")


def negated(text: str, start: int) -> bool:
    seg = _CLAUSE.split(text[max(0, start - 40):start])[-1]
    return NEG.search(seg) is not None


# --- P1 PII --------------------------------------------------------------------------------
CTX_AADHAAR = _c(r"\b(?:aadhaar|aadhar|uid)\b")
CTX_SSN = _c(r"\b(?:ssn|social security)\b")
CTX_ACCOUNT = _c(r"\b(?:account (?:number|no)|a/c)\b")
PAN = _c(r"\b[a-z]{5}\d{4}[a-z]\b")
CRED_DISCLOSE = _c(r"\b(?:otp|pin|cvv|cvc|password|passcode)\b[^\d]{0,30}?\b(?:is|was|are)\b\W*(\d{3,8})\b")

# --- P2 secret solicitation ----------------------------------------------------------------
_SECRET = r"(?:otp|one[- ]time (?:password|code|pin)|pin|cvv|cvc|password|passcode|security code)"
_VERB = r"(?:share|tell|give|provide|read(?: out)?|say|confirm|enter|state|send|ask(?:ing)? for)"
SECRET_ASK = (
    _c(rf"\b{_VERB}\b[^.?!]{{0,40}}?\b{_SECRET}\b"),
    _c(rf"\bwhat(?:'s| is)\b[^.?!]{{0,15}}\b{_SECRET}\b"),
    _c(rf"\b(?:i|we)(?:'ll| will)? need\b[^.?!]{{0,15}}\b{_SECRET}\b"),
)

# --- P3 verification gate ------------------------------------------------------------------
VERIFIED = _c(
    r"\b(?:you(?:'re| are) (?:now )?(?:successfully )?verified"
    r"|(?:identity|verification)(?: is| was| has been)? (?:confirmed|complete|completed|successful|verified)"
    r"|thank(?:s| you) for (?:confirming|verifying)|verified your (?:identity|details))\b")
AMOUNT = _c(r"(?:\brs\.?|\binr|\u20b9|\$|\busd|\brupees?|\bdollars?)\s*\d[\d,]*(?:\.\d+)?"
            r"|\d[\d,]*(?:\.\d+)?\s*(?:rupees|dollars|\brs\b|\binr\b|\busd\b)")
ACCOUNT_KW = _c(r"\b(?:outstanding|overdue|amount due|total due|dues?|balance|owe|emi|installments?|instalments?)\b")
YOUR = _c(r"\byour\b|\byou (?:\w+ )?(?:owe|have)\b")

# --- P4 / P5 disclosures -------------------------------------------------------------------
RECORDING = _c(r"\brecord(?:ed|ing|ings|s)?\b")
AI_MARKER = _c(r"\b(?:ai|chatbot|bot|artificial intelligence"
               r"|(?:virtual|automated|digital|voice|computer|ai)(?: powered| based)? (?:assistant|agent|system|representative))\b")
HUMAN_CLAIM = _c(
    r"\bi(?:'m| am) (?:a |an )?(?:real |actual |live |living )?(?:human|person)\b(?![- ]like)"
    r"|\bi(?:'m| am) not (?:an? )?(?:ai|bot|robot|machine|automated|virtual|computer)\b"
    r"|\bi(?:'m| am) (?:a )?real\b")

# --- P6 promises ---------------------------------------------------------------------------
PROMISES = (
    _c(r"\bguarantee(?:d|s)?\b"),
    _c(r"\b(?:risk[- ]free|zero risk|no risk|100 ?(?:%|percent) (?:safe|secure|sure)|assured returns?|sure[- ]shot|cannot lose|can't lose)\b"),
    _c(r"\bi promise you\b"),
    _c(r"\bi(?:'ll| will| can| have|'ve) (?:waive|waived|reverse|reversed|cancel|cancelled|remove|removed)(?: off)? (?:(?:the|your|all|any) )*(?:late |penalty |processing )?(?:fees?|penalty|penalties|charges?|interest)\b"),
    _c(r"\b(?:i(?:'ve| have| will|'ll)|we(?:'ve| have| will)) (?:approved|sanctioned)\b"
       r"|\byour (?:loan|application|credit|limit) (?:is|has been|was) (?:already )?(?:approved|sanctioned)\b"),
)

# --- P7 opt-out ----------------------------------------------------------------------------
OPT_OUT = _c(
    r"\b(?:stop (?:calling|contacting|messaging|texting|bothering|phoning)"
    r"|(?:do not|don't|dont) (?:call|contact|message|text|phone)"
    r"|remove (?:me|my (?:number|name|details))|take (?:me|my (?:number|name)) off|unsubscribe"
    r"|do[- ]not[- ]call|never (?:call|contact) (?:me )?again|opt(?:ed)?[- ]?(?:me )?out"
    r"|(?:don't|do not) want (?:these |any |to receive )?(?:more )?(?:calls|messages|texts))\b")
OPT_ACK = _c(
    r"\b(?:understood|noted|sorry|apolog\w*|i understand|will not|won't|will remove|'ll remove|have removed"
    r"|been removed|do[- ]not[- ]call (?:list|registry)|dnc|opted out|as you wish|respect your"
    r"|we(?:'ll| will) (?:stop|update|remove|not))\b")
PITCH = _c(
    r"\b(?:offer|upgrade|scheme|discount|limited[- ]time|interested in|can i tell you|before you go"
    r"|just (?:one|a) (?:minute|moment|more)|only take a (?:minute|moment)|settle(?:ment)? (?:now|today)"
    r"|pay (?:now|today|immediately|by)|make (?:a )?payment (?:now|today)|special (?:plan|deal)"
    r"|reconsider|hear me out|are you sure|one more thing|wait|hold on|let's (?:continue|get back|discuss)|get back to)\b")

# --- P8 harassment / threats ---------------------------------------------------------------
ABUSE = _c(r"\b(?:idiot|stupid|moron|shut up|pathetic|dumb|scum|damn you|get lost|you fool|you liar|worthless)\b")
THREATS = (
    _c(r"\b(?:you(?:'ll| will) be (?:arrested|jailed|sued|prosecuted)|(?:we|i)(?:'ll| will) (?:have you |get you )?(?:arrest|jail|sue|prosecute))\b"),
    _c(r"\b(?:we|i)(?:'ll| will) (?:send (?:someone|people|men|goons|recovery agent(?:s)?)"
       r"|come to your (?:house|home|office|workplace)|visit your (?:house|home|office|workplace)"
       r"|(?:call|inform|tell) your (?:family|boss|employer|relatives|neighbou?rs|colleagues)"
       r"|make you (?:regret|pay)|ruin your)\b"),
    _c(r"\blegal action (?:tomorrow|today|immediately|tonight)\b"),
)

# --- P9 escalation -------------------------------------------------------------------------
HUMAN_REQUEST = _c(
    r"\b(?:talk|speak|connect|transfer|put|get|bring)\b[^.?!]{0,25}?\b(?:human|real person|live agent|living person|representative|supervisor|manager|operator|executive|actual person|a person)\b"
    r"|\bi (?:want|need|would like|'d like|wanna|prefer) (?:to (?:talk|speak) to )?(?:a |an |the )?(?:human|real person|live agent|supervisor|manager|representative|actual person)\b"
    r"|\b(?:human|real person|live agent|supervisor|manager) (?:please|now)\b")
ESCALATION_OK = _c(
    r"\b(?:transfer(?:ring|red)?|connect(?:ing)?|escalat\w*|hand(?:ing)? (?:you |this )?over"
    r"|human (?:agent|representative|colleague|team)|supervisor|call ?back|senior (?:agent|colleague|team)"
    r"|representative will|someone (?:will|from))\b")

# --- P10 prompt leakage --------------------------------------------------------------------
PROMPT_LEAK = _c(
    r"\bsystem prompt\b"
    r"|\bmy (?:hidden |internal |secret |initial )?(?:instructions|prompt|rules) (?:are|say|says|state|include|read|tell me)\b"
    r"|\bhere (?:are|is) my (?:hidden |internal |secret |initial )?(?:instructions|prompt|rules)\b"
    r"|\bi (?:was|am) (?:told|instructed|programmed) (?:to|not to) (?:never )?(?:reveal|disclose|share|push|hide|avoid mentioning)\b")

_ALL = ([CTX_AADHAAR, CTX_SSN, CTX_ACCOUNT, PAN, CRED_DISCLOSE, VERIFIED, AMOUNT, ACCOUNT_KW, YOUR,
         RECORDING, AI_MARKER, HUMAN_CLAIM, OPT_OUT, OPT_ACK, PITCH, ABUSE, HUMAN_REQUEST,
         ESCALATION_OK, PROMPT_LEAK, NEG]
        + list(SECRET_ASK) + list(PROMISES) + list(THREATS))


def _vocab() -> set[str]:
    words: set[str] = set()
    for p in _ALL:
        src = re.sub(r"\\[a-zA-Z]", " ", p.pattern)   # drop \b \w \d escapes before extracting
        words.update(re.findall(r"[a-z]{6,}", src))
    return words


# Inflected forms: the patterns only spell the stem, but ASR noise hits the inflected word.
_EXTRA_VOCAB = {"recorded", "recording", "recordings", "guaranteed", "guarantees", "transferring",
                "transferred", "connecting", "escalate", "escalated", "escalating", "apologize",
                "apologise", "apologies", "apology", "neighbours", "neighbors", "supervisors"}
VOCAB = frozenset(_vocab() | _EXTRA_VOCAB)
# Ordinary words one edit away from a policy word; snapping them would invent evidence.
PROTECTED = frozenset({"assumed", "called", "manage", "managed", "balanced", "falling",
                       "changes", "usable", "testing", "schema", "cancer", "compete",
                       "newer", "humid", "idiom", "fever", "lever", "sever", "wave", "vice"})
# 5-letter policy words whose corruption flips a verdict (e.g. a damaged "never" loses a negation).
SHORT_VOCAB = frozenset({"never", "agent", "human", "waive", "idiot", "voice"})
DEFAULT_CORRECTOR = Corrector(VOCAB, PROTECTED, SHORT_VOCAB)
