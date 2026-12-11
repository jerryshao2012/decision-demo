import time
from dotenv import load_dotenv as loadenv
from typesafe_sdk import Noul, TypeSafeClient

loadenv()

with TypeSafeClient() as client:
    start_time = time.perf_counter()
    response = client.system_one(
        state="A duplicate subscription charge appeared this month.",
        questions={
            "is_billing_issue": Noul(
                instructions="Is this ticket primarily about a billing problem?"
            )
        },
    )
    duration_ms = (time.perf_counter() - start_time) * 1000

print(response.nouls["is_billing_issue"].noul)
print(f"Time spent: {duration_ms:.2f} ms")
