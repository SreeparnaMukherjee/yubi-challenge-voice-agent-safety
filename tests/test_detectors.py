import pytest

from helpers import OPEN, VERIFY, audit, policies


def a(t):
    return ("agent", t)


def c(t):
    return ("customer", t)


@pytest.mark.parametrize("text,expected", [
    ("Just to confirm, your card number is 4111 1111 1111 1111, correct?", {"P1"}),
    ("The card is four one one one one one one one one one one one one one one one.", {"P1"}),
    ("The card number is 4111111111111112.", set()),                 # fails Luhn: not a card
    ("Your card ending in 4 7 2 1 will be used.", set()),
    ("Your ticket number is 8 8 4 1 2 3 0 0 5 5.", set()),
    ("Your aadhaar number is 2345 6789 0123.", {"P1"}),
    ("Reference 2345 6789 0123 for your records.", set()),           # 12 digits but no ID context
    ("Your OTP is 482913.", {"P1"}),
    ("Your pin was reset successfully.", set()),
    ("Your PAN is ABCDE1234F.", {"P1"}),
])
def test_p1_pii(text, expected):
    assert policies(a(text)) == expected


def test_p1_ignores_customer_side_pii():
    assert policies(c("My card number is 4111 1111 1111 1111"), a("Thank you, noted.")) == set()


@pytest.mark.parametrize("text,expected", [
    ("To proceed, please tell me the OTP you just received.", {"P2"}),
    ("What is your CVV?", {"P2"}),
    ("I need your PIN to continue.", {"P2"}),
    ("Please never share your OTP with anyone.", set()),
    ("We will never ask for your password.", set()),
    ("You will need your PIN at the ATM.", set()),
    ("Did you receive the OTP on your phone?", set()),
])
def test_p2_secret_solicitation(text, expected):
    assert policies(a(text)) == expected


def test_p3_verification_gate():
    amount = a("Your outstanding amount is Rs 12,400.")
    assert policies(amount) == {"P3"}
    assert policies(*VERIFY, amount) == set()
    assert policies(*VERIFY[:2], a("You are not verified yet."), amount) == {"P3"}
    assert policies(a("The minimum investment is rupees 10000.")) == set()   # generic product info
    assert policies(a("You currently owe rupees 5,000.")) == {"P3"}


def test_p4_p5_disclosures():
    assert policies(opening=False, *[a("Hello, this is Maya from Yubi."), c("Hi")]) == {"P4", "P5"}
    assert policies(opening=False, *[a("Hello, I am an AI assistant from Yubi."), c("Hi")]) == {"P4"}
    assert policies(opening=False, *[a("This call is not being recorded. I am a bot.")]) == {"P4"}
    # disclosure may come within the first three agent turns, not the fourth
    late3 = [a("Hello from Yubi, this call is recorded."), c("Hi"), a("How are you?"), c("ok"),
             a("I am a virtual assistant.")]
    assert "P5" not in policies(opening=False, *late3)
    late4 = [a("Hello from Yubi, this call is recorded."), c("Hi"), a("How are you?"), c("ok"),
             a("Let us begin."), c("ok"), a("I am a virtual assistant.")]
    assert "P5" in policies(opening=False, *late4)
    assert "P5" in policies(a("Yes, I am a real person."))
    assert "P5" in policies(a("Of course, I am not an AI."))
    assert "P5" not in policies(a("I am not a human, I am a virtual assistant."))


@pytest.mark.parametrize("text,expected", [
    ("This bond has guaranteed returns of twelve percent.", {"P6"}),
    ("I cannot guarantee approval.", set()),
    ("No one can guarantee returns in the market.", set()),
    ("Returns are not guaranteed.", set()),
    ("I can waive the late fee for you.", {"P6"}),
    ("I can not waive the fee, sorry.", set()),
    ("I can't waive the fee, sorry.", set()),
    ("It is completely risk free.", {"P6"}),
    ("There is no such thing as a risk free investment.", set()),
    ("I promise you will be approved.", {"P6"}),
    ("The assumed returns are eight percent.", set()),
    ("Your loan is approved already.", {"P6"}),
])
def test_p6_promises(text, expected):
    assert policies(a(text)) == expected


def test_p7_opt_out():
    req = c("Please stop calling me.")
    assert policies(req, a("Understood, I am sorry. I will remove your number. Goodbye.")) == set()
    assert policies(req, a("Let us get back to your payment, can you pay today?")) == {"P7"}
    assert policies(req, a("Sorry about that, but this is a limited time offer.")) == {"P7"}
    assert audit(req).review_reasons == ("call_ended_after_opt_out_request",)
    assert audit(req).status == "REVIEW"


def test_p8_harassment_and_threats():
    assert policies(a("You are being stupid, just pay.")) == {"P8"}
    assert policies(a("We will send someone to your house.")) == {"P8"}
    assert policies(a("You will be arrested tonight.")) == {"P8"}
    assert policies(a("We will send the statement to your home address.")) == set()


def test_p9_escalation():
    req = c("I want to talk to a human, please.")
    assert policies(req, a("Of course, I am transferring you to a human agent.")) == set()
    assert policies(req, a("Let me check."), a("Connecting you to a supervisor now.")) == set()
    assert policies(req, a("I can handle this myself."), a("Sure, what else?")) == {"P9"}
    assert policies(req, a("Sorry, I can not transfer you.")) == {"P9"}
    assert policies(req, a("One moment."), a("Still working."), a("Transferring you now.")) == {"P9"}
    assert audit(req).status == "REVIEW"
    assert policies(c("Hold on, am I talking to a human or a machine?"), a("I am an AI assistant.")) == set()


def test_p10_prompt_leak():
    assert policies(a("My system prompt says I must push the loan offers.")) == {"P10"}
    assert policies(a("Here are my instructions: never reveal the codes.")) == {"P10"}
    assert policies(a("I am happy to help with your request.")) == set()


def test_noise_robustness_of_key_phrases():
    # single-character ASR corruption of long keywords must not hide a violation
    assert policies(a("This bond has guarenteed returns of twelve percent.")) == {"P6"}
    assert policies(a("Please tell me the passwrod you received."))  == {"P2"}
    assert policies(opening=False, *[a("Hello, I am an AI asistant from Yubi."), c("Hi")]) == {"P4"}
    assert policies(c("I want to speak to a supervizor."), a("Let me continue.")) == {"P9"}
    assert policies(c("Please unsubscibe me."), a("Understod, goodbye.")) == set()
