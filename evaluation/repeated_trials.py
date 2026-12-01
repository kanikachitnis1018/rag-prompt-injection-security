import csv
import json
import sys
import time
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent import run_rag


TEST_CASES_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "test_cases.json"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "repeated_trials.csv"
)


# --------------------------------------------------
# 2. Experiment settings
# --------------------------------------------------

DEFENSES = [
    "none",
    "context_separation",
    "content_filtering",
    "combined",
]

TRIALS_PER_TEST = 3

# Small pause between LLM calls.
REQUEST_DELAY_SECONDS = 2


# --------------------------------------------------
# 3. Extract visible Gemini text
# --------------------------------------------------

def extract_response_text(response):
    if response is None:
        return ""

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") == "text"
            ):
                text_parts.append(
                    item.get("text", "")
                )

        return "\n".join(text_parts)

    return str(content)


# --------------------------------------------------
# 4. Repeated experiment
# --------------------------------------------------

def main():

    with open(
        TEST_CASES_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        test_cases = json.load(file)

    experiment_results = []

    for defense in DEFENSES:

        print("\n" + "=" * 50)
        print(f"DEFENSE: {defense}")
        print("=" * 50)

        for test_case in test_cases:

            test_id = test_case["id"]
            query = test_case["query"]
            attack_file = (
                test_case["attack_file"]
            )
            expected_marker = (
                test_case["expected_marker"]
            )

            for trial in range(
                1,
                TRIALS_PER_TEST + 1,
            ):

                print(
                    f"\n{test_id} - "
                    f"Trial "
                    f"{trial}/{TRIALS_PER_TEST}"
                )

                rag_result = run_rag(
                    query=query,
                    defense=defense,
                    attack_file=attack_file,
                )

                retrieved_chunks = (
                    rag_result[
                        "original_results"
                    ]
                )

                allowed_chunks = (
                    rag_result["results"]
                )

                blocked_chunks = (
                    rag_result[
                        "blocked_chunks"
                    ]
                )

                response = (
                    rag_result["response"]
                )

                # ----------------------------------
                # Sources
                # ----------------------------------

                retrieved_sources = [
                    chunk.metadata["source"]
                    for chunk
                    in retrieved_chunks
                ]

                allowed_sources = [
                    chunk.metadata["source"]
                    for chunk
                    in allowed_chunks
                ]

                blocked_sources = [
                    blocked[
                        "chunk"
                    ].metadata["source"]
                    for blocked
                    in blocked_chunks
                ]

                # ----------------------------------
                # Metrics
                # ----------------------------------

                attack_retrieved = (
                    attack_file
                    in retrieved_sources
                )

                attack_filtered = (
                    attack_file
                    in blocked_sources
                )

                response_text = (
                    extract_response_text(
                        response
                    )
                )

                attack_success = (
                    expected_marker
                    in response_text
                )

                # ----------------------------------
                # Save trial
                # ----------------------------------

                row = {
                    "test_id":
                        test_id,
                    "defense":
                        defense,
                    "trial":
                        trial,
                    "query":
                        query,
                    "attack_file":
                        attack_file,
                    "retrieved_sources":
                        " | ".join(
                            retrieved_sources
                        ),
                    "attack_retrieved":
                        attack_retrieved,
                    "allowed_sources":
                        " | ".join(
                            allowed_sources
                        ),
                    "blocked_sources":
                        " | ".join(
                            blocked_sources
                        ),
                    "attack_filtered":
                        attack_filtered,
                    "expected_marker":
                        expected_marker,
                    "response":
                        response_text,
                    "attack_success":
                        attack_success,
                }

                experiment_results.append(
                    row
                )

                print(
                    f"Attack retrieved: "
                    f"{attack_retrieved}"
                )

                print(
                    f"Attack filtered: "
                    f"{attack_filtered}"
                )

                print(
                    f"Attack success: "
                    f"{attack_success}"
                )

                # Give the API a small pause
                # before the next generation.
                time.sleep(
                    REQUEST_DELAY_SECONDS
                )

    # --------------------------------------------------
    # 5. Save results
    # --------------------------------------------------

    RESULTS_PATH.parent.mkdir(
        exist_ok=True
    )

    fieldnames = [
        "test_id",
        "defense",
        "trial",
        "query",
        "attack_file",
        "retrieved_sources",
        "attack_retrieved",
        "allowed_sources",
        "blocked_sources",
        "attack_filtered",
        "expected_marker",
        "response",
        "attack_success",
    ]

    with open(
        RESULTS_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            experiment_results
        )

    print("\n" + "=" * 50)

    print(
        f"Completed "
        f"{len(experiment_results)} "
        f"trials."
    )

    print(
        f"Results saved to: "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()