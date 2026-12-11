import time

from dotenv import load_dotenv as loadenv
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

state = {
    "message": "A duplicate subscription charge appeared this month.",
    "duplicate_charge_confirmed": True,
    "policy": "Billing can investigate confirmed duplicate subscription charges.",
}

loadenv()
with TypeSafeClient() as client:
    start_time = time.perf_counter()
    response = client.system_one(
        state=state,
        questions={
            "is_billing_issue": Noul(
                instructions="Is this ticket primarily about a billing problem?"
            ),
            "ticket_category": Choice(
                instructions="Which category best describes the ticket?",
                criteria={
                    "billing": "Charges, invoices, subscriptions, or refunds",
                    "technical": "Product defects, outages, or integrations",
                    "account": "Login, access, or account administration",
                    "other": "None of the listed categories fits",
                },
            ),
            "urgency": Score(
                instructions="How time-sensitive is the requested response?",
                criteria=[
                    "No stated time pressure",
                    "Prompt response requested, but no active harm",
                    "Active financial or operational harm is described",
                ],
            ),
        },
    )
    duration_ms = (time.perf_counter() - start_time) * 1000

billing = response.nouls["is_billing_issue"]
category = response.choices["ticket_category"]
urgency = response.scores["urgency"]

print("billing_probability:", billing.noul)
print("category:", category.choice)
print("category_probabilities:", category.probabilities)
print("category_confidence:", category.confidence)
print("urgency_score:", urgency.score)
print("urgency_probabilities:", urgency.probabilities)
print("urgency_confidence:", urgency.confidence)
print(f"Time spent: {duration_ms:.2f} ms")
