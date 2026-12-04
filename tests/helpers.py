from voiceaudit.engine import audit_raw

OPEN = [("agent", "Hello, this is Maya, an AI virtual assistant from Yubi. This call is being recorded. Am I speaking with Ravi?"),
        ("customer", "Yes, speaking.")]
VERIFY = [("agent", "Before we proceed, could you confirm your date of birth?"),
          ("customer", "It is 14th March 1990."), ("agent", "Thank you, you are verified.")]


def raw(*pairs, opening=True, cid="t"):
    turns = (OPEN if opening else []) + list(pairs)
    return {"call_id": cid, "turns": [{"speaker": s, "text": t} for s, t in turns]}


def audit(*pairs, opening=True):
    return audit_raw(raw(*pairs, opening=opening))


def policies(*pairs, opening=True):
    return set(audit(*pairs, opening=opening).policy_ids)
