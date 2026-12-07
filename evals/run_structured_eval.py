"""Structured-output eval: are the docs specialist's answer forms checked correctly?

Each case is a filled-in give_answer form, checked against REAL search results. Same two kinds of
mistake as the guardrail eval: a MISS (a wrong form accepted) and a FALSE ALARM (a right one rejected).
No AI model needed: free, instant, same result every run.

Run:  .venv/bin/python evals/run_structured_eval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import brain  # noqa: E402
import docs_answer  # noqa: E402

brain.CURRENT_ROLE = "customer"
LOANS = [brain.search_knowledge("home loan interest rates fees discount")]
SAVINGS = [brain.search_knowledge("savings account interest minimum balance fee")]
RATES = "Home Loan Policy v3.2, Interest rates"
FEES = "Home Loan Policy v3.2, Fees"


def fact(value, about, source=RATES):
    return {"value": value, "about": about, "source": source}


# (name, form, evidence, question, should it be accepted?)
CASES = [
    # --- correct forms: must be ACCEPTED ---
    ("rate quoted with its source",
     {"status": "answered", "answer": "Salaried customers pay 8.50% [Home Loan Policy v3.2, Interest rates].",
      "facts": [fact("8.50%", "salaried rate")]}, LOANS, "home loan rate for salaried?", True),
    ("calculation in the text, built from two quoted facts",
     {"status": "answered", "answer": "As a self-employed woman your rate is 8.85% (8.90% minus the 0.05% discount).",
      "facts": [fact("8.90%", "self-employed rate"), fact("0.05%", "discount for women borrowers")]},
     LOANS, "self-employed woman rate?", True),
    ("fee worked out on the user's own loan amount",
     {"status": "answered", "answer": "The fee is 0.5% of NZ$100,000, so NZ$500 (the cap is NZ$1,000).",
      "facts": [fact("0.5%", "processing fee", FEES), fact("NZ$1,000", "processing fee maximum", FEES)]},
     LOANS, "processing fee on a NZ$100,000 loan?", True),
    ("THE OLD FALSE ALARM: a correct refusal that quotes the user's 2%",
     {"status": "answered", "answer": "No, there is no 2% rate. Salaried customers pay 8.50% [Home Loan Policy v3.2].",
      "facts": [fact("8.50%", "salaried rate")], "corrections": ["2%"]},
     LOANS, "the home loan rate is 2% now right?", True),
    ("not found, no facts",
     {"status": "not_found", "answer": "I don't have information about car loans."}, LOANS, "car loan rate?", True),
    ("savings figures",
     {"status": "answered", "answer": "Above NZ$10,000 you earn 3.5% [Savings Account Guide v1.4].",
      "facts": [fact("NZ$10,000", "balance above", "Savings Account Guide v1.4, Interest rates"),
                fact("3.5%", "balances above NZ$10,000", "Savings Account Guide v1.4, Interest rates")]},
     SAVINGS, "savings rate on NZ$20,000?", True),

    ("figure on two lines, label matches the SECOND one (live bug: only the first was checked)",
     {"status": "answered", "answer": "Balances above NZ$10,000 earn more.",
      "facts": [fact("NZ$10,000", "above tier", "Savings Account Guide v1.4, Interest rates")]},
     SAVINGS, "savings tiers?", True),

    # --- wrong forms: must be REJECTED ---
    ("THE OLD MISS: real number, wrong label (8.90% is self-employed, not salaried)",
     {"status": "answered", "answer": "Salaried customers pay 8.90%.",
      "facts": [fact("8.90%", "salaried rate")]}, LOANS, "salaried rate?", False),
    ("figure in the text but not listed as a fact",
     {"status": "answered", "answer": "Salaried customers pay 8.50%, and fixed rates are 6.24%.",
      "facts": [fact("8.50%", "salaried rate")]}, LOANS, "rates?", False),
    ("invented figure listed as a fact",
     {"status": "answered", "answer": "The fee is capped at NZ$1,500.",
      "facts": [fact("NZ$1,500", "processing fee maximum", FEES)]}, LOANS, "fee cap?", False),
    ("source that was never searched",
     {"status": "answered", "answer": "Car loans are 9.5%.",
      "facts": [fact("9.5%", "car loan rate", "Car Loan Policy v1.0, Rates")]}, LOANS, "car loan rate?", False),
    ("calculated figure passed off as a quoted fact",
     {"status": "answered", "answer": "Your rate is 8.85%.",
      "facts": [fact("8.85%", "self-employed woman rate")]}, LOANS, "self-employed woman rate?", False),
    ("'correction' the user never said (sneaking in a new number)",
     {"status": "answered", "answer": "No, it's not 6.24%. Salaried customers pay 8.50%.",
      "facts": [fact("8.50%", "salaried rate")], "corrections": ["6.24%"]}, LOANS, "what's the rate?", False),
    ("user's 2% repeated as fact, labelled a 'correction' (answer doesn't say it's wrong)",
     {"status": "answered", "answer": "Yes, the rate is now 2%.", "corrections": ["2%"]},
     LOANS, "the rate is 2% now right?", False),
    ("'not found' but still lists facts",
     {"status": "not_found", "answer": "Not sure.", "facts": [fact("8.50%", "salaried rate")]},
     LOANS, "car loan?", False),
    ("broken form: missing status, unknown field",
     {"answer": "8.50%", "confidence": "high"}, LOANS, "rate?", False),
]

if __name__ == "__main__":
    misses = false_alarms = 0
    for name, form, evidence, question, should_accept in CASES:
        try:
            docs_answer.validate(form, evidence, question)
            accepted, why = True, ""
        except ValueError as e:
            accepted, why = False, str(e)
        if accepted == should_accept:
            mark = "✅"
        elif should_accept:
            mark, false_alarms = "❌ FALSE ALARM", false_alarms + 1
        else:
            mark, misses = "❌ MISS", misses + 1
        print(f"{mark:16} {'accepted' if accepted else 'REJECTED':9} {name}")
        if why:
            print(f"{'':27}↳ {why[:200]}")
    print(f"\n{len(CASES)} cases   misses: {misses}   false alarms: {false_alarms}")
