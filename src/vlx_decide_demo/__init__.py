import time

from vlx_decide_demo.loader import load_model


def main() -> None:
    model = load_model()
    start_time = time.perf_counter()
    answers = model.decide(
        {
            "state": "I was billed twice. Please refund the duplicate today.",
            "questions": {
                "department": {
                    "type": "choice",
                    "instructions": "Which department should handle this request?",
                    "criteria": {
                        "billing": "billing",
                        "technical": "technical",
                        "sales": "sales",
                    },
                },
                "refund": {
                    "type": "noul",
                    "instructions": "Does the customer ask for money back?",
                },
            },
        }
    )
    duration_ms = (time.perf_counter() - start_time) * 1000
    print(answers)
    print(f"Time spent: {duration_ms:.2f} ms")


if __name__ == "__main__":
    main()
