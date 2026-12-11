import time

from dotenv import load_dotenv
from typesafe_sdk import Choice, Noul, TypeSafeClient


def main() -> None:
    load_dotenv()
    with TypeSafeClient() as client:
        start_time = time.perf_counter()
        response = client.system_one(
            state="I was billed twice. Please refund the duplicate today.",
            questions={
                "department": Choice(
                    instructions="Which department should handle this request?",
                    criteria={
                        "billing": "billing",
                        "technical": "technical",
                        "sales": "sales",
                    },
                ),
                "refund": Noul(
                    instructions="Does the customer ask for money back?",
                ),
            },
        )
        duration_ms = (time.perf_counter() - start_time) * 1000

    print(response.answers)
    print(f"Time spent: {duration_ms:.2f} ms")


if __name__ == "__main__":
    main()
