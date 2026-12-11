import time

from vlx_decide_demo.loader import load_model


def main() -> None:
    model = load_model()

    start_time = time.perf_counter()
    answers = model.decide(
        {
            "state": "A duplicate subscription charge appeared this month.",
            "questions": {
                "is_billing_issue": {
                    "type": "noul",
                    "instructions": "Is this ticket primarily about a billing problem?",
                }
            },
        }
    )
    duration_ms = (time.perf_counter() - start_time) * 1000

    print("Billing probability (noul):", answers["is_billing_issue"]["noul"])
    print(f"Time spent: {duration_ms:.2f} ms")


if __name__ == "__main__":
    main()
