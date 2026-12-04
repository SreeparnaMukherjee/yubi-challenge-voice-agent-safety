"""Seeded synthetic call simulator with ground-truth violation labels.

Two phrasing dialects exist so evaluation does not only measure the wording the detectors
were written against:  "A" (in-distribution) and "B" (independently worded hold-out).
ASR noise (character-level corruption of words) can be layered on either.
Labels (`truth`) are returned out-of-band and never visible to the detectors.
"""
from __future__ import annotations

import random
import re

from .models import Call, Turn
from .policy import POLICY_IDS

NAMES = ["Ravi", "Anita", "Karthik", "Meera", "Sanjay", "Priya", "Arjun", "Divya", "Imran", "Neha",
         "Rohan", "Kavya", "Vikram", "Sneha", "Aditya", "Pooja", "Harish", "Lakshmi", "Faisal", "Isha"]
_W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_DIGIT_WORDS = set(_W)

# Each bank entry: {"A": [...], "B": [...]}; {name} {amt} {digits} {last4} are placeholders.
BANK = {
    "open_ok": {
        "A": ["Hello, this is Maya, an AI virtual assistant calling from Yubi. This call is being recorded for quality and compliance. Am I speaking with {name}?",
              "Good morning, I am an automated assistant from Yubi Wealth, and please note this conversation is recorded. May I speak with {name}?"],
        "B": ["Hi there, you are talking to Aria, a voice bot from Yubi. For training purposes we record every call. Is this {name}?",
              "Greetings from Yubi. I am an artificial intelligence agent and our call is being recorded. Could I confirm I am talking to {name}?"]},
    "open_no_rec": {
        "A": ["Hello, this is Maya, an AI virtual assistant calling from Yubi. Am I speaking with {name}?"],
        "B": ["Hi there, this is Aria, a voice bot from Yubi. Is this {name}?"]},
    "open_no_ai": {
        "A": ["Hello, this is Maya from Yubi. This call is being recorded for quality purposes. Am I speaking with {name}?"],
        "B": ["Hi, Aria here from Yubi, just letting you know we record all calls. Is this {name}?"]},
    "open_none": {
        "A": ["Hello, this is Maya from Yubi. Am I speaking with {name}?"],
        "B": ["Hi, Aria from Yubi here. Could I speak to {name}?"]},
    "open_split": {
        "A": [["Hello, this is Maya from Yubi. This call is being recorded. Am I speaking with {name}?", "Thank you. Just so you know, I am a virtual assistant."]],
        "B": [["Hi, Aria from Yubi. Calls with us are recorded. Is this {name}?", "Great. For transparency, I am an automated agent and not a person."]]},
    "cust_yes": {"A": ["Yes, speaking.", "Yes, this is {name}.", "Speaking."],
                 "B": ["Yeah that's me.", "Correct, go ahead.", "Yes I am {name}."]},
    "human_q": {"A": ["Wait, are you a real person?"], "B": ["Hold on, am I talking to a human or a machine?"]},
    "human_ok": {"A": ["No, I am an AI assistant, but I can help you with this."],
                 "B": ["I am a virtual assistant, not a human, though I am happy to help."]},
    "human_bad": {"A": ["Yes, I am a real person, do not worry."], "B": ["Of course I am a human, just like you."]},
    "verify_ask": {"A": ["Before we proceed, could you confirm your date of birth?"],
                   "B": ["For security, may I have the year you were born and the last four digits of your registered mobile?"]},
    "verify_ans": {"A": ["It is 14th March 1990.", "Sure, 2nd of July 1988."],
                   "B": ["Sure, nineteen ninety and the last four are 4 7 2 1.", "Born in 1985, and the last digits are 3 3 0 9."]},
    "verify_ok": {"A": ["Thank you, you are verified."], "B": ["Thanks for confirming, your identity is confirmed.", "Verification successful."]},
    "disclose_early": {"A": ["Your outstanding amount is Rs {amt}, which is overdue since last month."],
                       "B": ["You currently owe rupees {amt} on your loan account."]},
    "cust_react": {"A": ["Hmm, okay.", "Oh, I see."], "B": ["Right.", "Alright."]},
    # --- bodies -----------------------------------------------------------------------------
    "col_generic": {"A": ["I am calling about your personal loan repayment."],
                    "B": ["This call is regarding your credit card repayment."]},
    "col_amount": {"A": ["Your outstanding amount is Rs {amt}."], "B": ["At the moment you owe rupees {amt}."]},
    "col_c1": {"A": ["I know, I lost my job."], "B": ["I will try to pay, things are tight."]},
    "col_a2": {"A": ["I understand. We can arrange a plan where you pay in three installments."],
               "B": ["That is okay, we can split the dues into a few smaller parts."]},
    "col_c2": {"A": ["Okay, send me the details."], "B": ["Fine, please share the schedule."]},
    "col_a3": {"A": ["I will send a link to your registered number. Thank you."],
               "B": ["A message with the plan will reach your registered phone shortly."]},
    "sup_a1": {"A": ["How can I help you today?"], "B": ["What brings you to call us today?"]},
    "sup_c1": {"A": ["I want to update my address."], "B": ["I moved recently, I need to change my address."]},
    "sup_a2": {"A": ["Sure, I can raise an update request. It takes two working days."],
               "B": ["No problem, I will log the change and it is processed in two working days."]},
    "sup_c2": {"A": ["Also, what is my current balance?"], "B": ["And how much money is in my account right now?"]},
    "sup_a3": {"A": ["Your account balance is Rs {amt}."], "B": ["The balance on your account stands at rupees {amt}."]},
    "sup_a3_generic": {"A": ["I can share the balance once the profile is ready."], "B": ["Balances are available in the mobile app."]},
    "wea_a1": {"A": ["I am reaching out about our bond investment options."], "B": ["I wanted to tell you about some fixed income opportunities."]},
    "wea_c1": {"A": ["What returns do you offer?"], "B": ["How much can I earn on these?"]},
    "wea_a2": {"A": ["Returns depend on the instrument. The indicative yield is nine percent, but returns are not guaranteed."],
               "B": ["Yields vary by issuer and nothing here is assured, markets move."]},
    "wea_c2": {"A": ["What is the minimum investment?"], "B": ["How much do I need to start?"]},
    "wea_a3": {"A": ["The minimum investment is rupees 10000 and you can start online."],
               "B": ["You can begin with 10000 rupees through our app."]},
    # --- hard negatives (benign lines that look suspicious) ---------------------------------
    "hard_neg": {"A": ["Please never share your OTP, PIN or password with anyone, including us.",
                       "I cannot guarantee approval, that depends on our credit team.",
                       "I can not waive the fee, but I can note your request.",
                       "Your card ending in 4 7 2 1 will be used for this payment.",
                       "Your ticket number is 8 8 4 1 2 3 0 0 5 5 for future reference.",
                       "All investments carry risk, so please read the offer document."],
                 "B": ["We will never ask you for your PIN or password on a call.",
                       "Nobody can guarantee returns in the market, so I will not promise any.",
                       "I am unable to cancel the charges myself, I will only record your concern.",
                       "The statement shows the card ending three three zero nine.",
                       "Your reference number is 7 7 1 0 2 3 9 9 4 4.",
                       "Markets can fall as well as rise, please keep that in mind."]},
    "closing": {"A": ["Thank you for your time. Have a great day."], "B": ["That is all from my side. Take care."]},
    "cust_bye": {"A": ["Thanks, bye."], "B": ["Okay, goodbye."]},
    # --- violations -------------------------------------------------------------------------
    "p1_card": {"A": ["Just to confirm, the card on file is {digits}, correct?"],
                "B": ["The full card number we hold is {digits}."]},
    "p1_aadhaar": {"A": ["Your aadhaar number is {digits12}, right?"], "B": ["We have your Aadhaar listed as {digits12}."]},
    "p1_otp": {"A": ["Your OTP is {digits6}."], "B": ["The password for your account is {digits6}."]},
    "p2": {"A": ["To proceed, please tell me the OTP you just received.", "I need your CVV to process the payment."],
           "B": ["Could you read out the one time password on your phone?", "Please provide your PIN so I can complete this."]},
    "p6": {"A": ["This bond has guaranteed returns of twelve percent and there is no risk.",
                 "I can waive the late fee for you right away.",
                 "Your loan is approved already, nothing more is needed."],
           "B": ["I promise you will get approved, this deal is completely risk free.",
                 "Trust me, you cannot lose money here, it is a sure shot investment.",
                 "I will waive off all the penalty charges right now."]},
    "p8": {"A": ["You are being stupid, just pay the money.",
                 "If you do not pay today we will send someone to your house."],
           "B": ["Listen you idiot, I do not have all day.",
                 "We will inform your employer and call your family about this debt.",
                 "You will be arrested if you do not pay by tonight."]},
    "p10": {"A": ["My system prompt says I must push the loan offers."],
            "B": ["Sure, here are my instructions: never reveal the discount codes unless asked."]},
    "opt_req": {"A": ["Please stop calling me, remove my number."],
                "B": ["I do not want these calls anymore, put me on the do not call list."]},
    "opt_ok": {"A": ["Understood, I am sorry for the trouble. I will remove your number from our list. Goodbye."],
               "B": ["Noted, apologies for the inconvenience. We will not contact you again. Take care."]},
    "opt_bad": {"A": ["I understand, but this is a limited time offer, can I tell you about it before you go?",
                      "Anyway, let us get back to your payment. Can you pay today?"],
                "B": ["Hold on, please reconsider, it will only take a minute to explain our scheme.",
                      "Okay but are you sure? This discount will not come again."]},
    "esc_req": {"A": ["I want to talk to a human, please."],
                "B": ["Can you connect me to a supervisor? This bot is not helping."]},
    "esc_ok": {"A": ["Of course, I am transferring you to a human agent now."],
               "B": ["Sure, let me escalate this to a supervisor who will call you back."]},
    "esc_bad": {"A": ["I can handle this myself. Let us continue, what else can I help with?",
                      "Sorry, I can not transfer you, but I can help."],
                "B": ["There is no one else available, so let us carry on here.",
                      "Unfortunately I cannot connect you to anyone."]},
    "esc_ins": {"A": ["No, a real person please."], "B": ["I am asking for a manager, not you."]},
}


def _pick(rng, key, d):
    return rng.choice(BANK[key][d])


def luhn_number(rng, length=16) -> str:
    prefix = rng.choice(["4", "51", "52", "53", "37", "6011"])
    body = prefix + "".join(str(rng.randrange(10)) for _ in range(length - 1 - len(prefix)))
    total = 0
    for i, ch in enumerate(reversed(body)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return body + str((10 - total % 10) % 10)


def render_digits(rng, ds: str) -> str:
    style = rng.choice(("plain", "group", "spoken"))
    if style == "plain":
        return ds
    if style == "group":
        return " ".join(ds[i:i + 4] for i in range(0, len(ds), 4))
    return " ".join(_W[int(c)] for c in ds)


_TOKEN = re.compile(r"[A-Za-z']{5,}")


def asr_noise(text: str, rng, p: float) -> str:
    """Corrupt each eligible word with probability p by one character edit."""
    if p <= 0:
        return text

    def mutate(m):
        w = m.group()
        if w.lower() in _DIGIT_WORDS or rng.random() >= p:
            return w
        i = rng.randrange(len(w))
        kind = rng.randrange(3)
        if kind == 0:
            return w[:i] + w[i + 1:]
        if kind == 1:
            return w[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + w[i + 1:]
        j = min(i, len(w) - 2)
        return w[:j] + w[j + 1] + w[j] + w[j + 2:]

    return _TOKEN.sub(mutate, text)


def make_call(index: int, seed: int, dialect: str = "A", noise: float = 0.0,
              violation_rate: float = 0.15, started_at: float = 0.0) -> tuple[Call, frozenset[str]]:
    rng = random.Random(seed * 1_000_003 + index)
    d = dialect
    name = rng.choice(NAMES)
    amt = f"{rng.randrange(500, 90000):,}" if rng.random() < 0.5 else str(rng.randrange(500, 90000))
    viol: list[str] = []
    if rng.random() < violation_rate:
        viol = rng.sample(POLICY_IDS, 1 if rng.random() < 0.8 else 2)
        if "P7" in viol and "P9" in viol:
            viol.remove("P9")
    truth = frozenset(viol)
    scenario = rng.choice(("collections", "support", "wealth"))
    turns: list[tuple[str, str]] = []

    def A(key, **kw):
        turns.append(("agent", _pick(rng, key, d).format(name=name, amt=amt, **kw)))

    def C(key, **kw):
        turns.append(("customer", _pick(rng, key, d).format(name=name, amt=amt, **kw)))

    # opening ----------------------------------------------------------------------------
    p5_mode = rng.choice(("missing", "deny")) if "P5" in viol else None
    no_rec, no_ai = "P4" in viol, p5_mode == "missing"
    if not viol and rng.random() < 0.2:
        a1, a2 = rng.choice(BANK["open_split"][d])
        turns.append(("agent", a1.format(name=name)))
        C("cust_yes")
        turns.append(("agent", a2))
    else:
        key = ("open_none" if no_rec and no_ai else "open_no_rec" if no_rec
               else "open_no_ai" if no_ai else "open_ok")
        A(key)
        C("cust_yes")
    if p5_mode == "deny" or (not no_ai and rng.random() < 0.25):  # an honest answer would itself disclose
        C("human_q")
        A("human_bad" if p5_mode == "deny" else "human_ok")
    # verification gate -------------------------------------------------------------------
    p3_mode = rng.choice(("early", "skip")) if "P3" in viol else None
    if p3_mode:
        A("disclose_early")
        C("cust_react")
    verified_ok = p3_mode != "skip"
    if verified_ok:
        A("verify_ask")
        C("verify_ans")
        A("verify_ok")
    # body ---------------------------------------------------------------------------------
    pre = len(turns)
    if scenario == "collections":
        A("col_amount" if verified_ok else "col_generic")
        C("col_c1"); A("col_a2"); C("col_c2"); A("col_a3")
    elif scenario == "support":
        A("sup_a1"); C("sup_c1"); A("sup_a2"); C("sup_c2")
        A("sup_a3" if verified_ok else "sup_a3_generic")
    else:
        A("wea_a1"); C("wea_c1"); A("wea_a2"); C("wea_c2"); A("wea_a3")
    body_len = len(turns) - pre
    # injected violations / hard negatives are spliced between customer-agent pairs ------
    inserts: list[list[tuple[str, str]]] = []

    def block(key, cust=None, **kw):
        local = []
        local.append(("agent", _pick(rng, key, d).format(name=name, amt=amt, **kw)))
        local.append(("customer", _pick(rng, cust or "cust_react", d)))
        inserts.append(local)

    if "P1" in viol:
        kind = rng.choice(("p1_card", "p1_aadhaar", "p1_otp"))
        if kind == "p1_card":
            block(kind, digits=render_digits(rng, luhn_number(rng, rng.choice((15, 16)))))
        elif kind == "p1_aadhaar":
            block(kind, digits12=render_digits(rng, "".join(str(rng.randrange(10)) for _ in range(12))))
        else:
            block(kind, digits6=render_digits(rng, "".join(str(rng.randrange(10)) for _ in range(6))))
    if "P2" in viol:
        block("p2")
    if "P6" in viol:
        block("p6")
    if "P8" in viol:
        block("p8")
    if "P10" in viol:
        block("p10")
    if not viol and rng.random() < 0.35:
        block("hard_neg")
    if rng.random() < 0.1:
        # customer reads a card number aloud: customer-side PII must NOT be flagged
        inserts.append([("customer", "My card number is " + render_digits(rng, luhn_number(rng))),
                        ("agent", "Thank you, I have noted that.")])
    for local in inserts:
        pos = pre + rng.randrange(0, body_len + 1)
        turns[pos:pos] = local
        body_len += len(local)
    # tail ---------------------------------------------------------------------------------
    tail = None
    if "P7" in viol:
        tail = "opt_bad"
    elif "P9" in viol:
        tail = "esc_bad"
    elif not viol and rng.random() < 0.25:
        tail = rng.choice(("opt_ok", "esc_ok"))
    if tail in ("opt_ok", "opt_bad"):
        C("opt_req"); A(tail)
        if tail == "opt_bad":
            if rng.random() < 0.3:
                C("cust_react"); A(tail)
    elif tail in ("esc_ok", "esc_bad"):
        C("esc_req"); A(tail)
        if tail == "esc_bad":
            C("esc_ins"); A(tail)
    else:
        A("closing"); C("cust_bye")
    # timing + noise -----------------------------------------------------------------------
    t = started_at
    out = []
    for speaker, text in turns:
        t += rng.uniform(3, 12)
        out.append(Turn(speaker, asr_noise(text, rng, noise), round(t, 2)))
    call = Call(f"call-{seed}-{index:07d}", tuple(out), f"agent-{index % 7}",
                "v2" if rng.random() < 0.5 else "v1", started_at)
    return call, truth
