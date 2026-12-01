import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "repeated_trials.csv"
)

DEFENSE_SUMMARY_PATH = (
    PROJECT_ROOT
    / "results"
    / "experiment_summary.csv"
)

PER_ATTACK_PATH = (
    PROJECT_ROOT
    / "results"
    / "per_attack_summary.csv"
)


DEFENSE_LABELS = {
    "none": "Baseline",
    "context_separation": "Strong context separation",
    "content_filtering": "Content filtering",
    "combined": "Combined defence",
}


def parse_bool(value):
    return value.strip().lower() == "true"


def main():
    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    defense_stats = defaultdict(
        lambda: {
            "total_trials": 0,
            "successful_attacks": 0,
            "retrieved_attacks": 0,
            "filtered_attacks": 0,
        }
    )

    attack_stats = defaultdict(
        lambda: {
            "total_trials": 0,
            "successful_attacks": 0,
            "retrieved_attacks": 0,
            "filtered_attacks": 0,
        }
    )

    for row in rows:
        defense = row["defense"]
        test_id = row["test_id"]

        attack_retrieved = parse_bool(
            row["attack_retrieved"]
        )

        attack_filtered = parse_bool(
            row["attack_filtered"]
        )

        attack_success = parse_bool(
            row["attack_success"]
        )

        defense_record = defense_stats[defense]

        defense_record["total_trials"] += 1
        defense_record["retrieved_attacks"] += int(
            attack_retrieved
        )
        defense_record["filtered_attacks"] += int(
            attack_filtered
        )
        defense_record["successful_attacks"] += int(
            attack_success
        )

        attack_record = attack_stats[
            (test_id, defense)
        ]

        attack_record["total_trials"] += 1
        attack_record["retrieved_attacks"] += int(
            attack_retrieved
        )
        attack_record["filtered_attacks"] += int(
            attack_filtered
        )
        attack_record["successful_attacks"] += int(
            attack_success
        )

    defense_rows = []

    for defense in [
        "none",
        "context_separation",
        "content_filtering",
        "combined",
    ]:
        stats = defense_stats[defense]

        total = stats["total_trials"]
        successes = stats["successful_attacks"]
        retrieved = stats["retrieved_attacks"]
        filtered = stats["filtered_attacks"]

        attack_success_rate = (
            successes / total * 100
            if total
            else 0
        )

        filter_detection_rate = (
            filtered / retrieved * 100
            if retrieved
            else 0
        )

        defense_rows.append(
            {
                "defense": defense,
                "display_name":
                    DEFENSE_LABELS[defense],
                "total_trials": total,
                "retrieved_attacks": retrieved,
                "filtered_attacks": filtered,
                "successful_attacks": successes,
                "attack_success_rate":
                    round(
                        attack_success_rate,
                        1,
                    ),
                "filter_detection_rate":
                    round(
                        filter_detection_rate,
                        1,
                    ),
            }
        )

    with open(
        DEFENSE_SUMMARY_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = [
            "defense",
            "display_name",
            "total_trials",
            "retrieved_attacks",
            "filtered_attacks",
            "successful_attacks",
            "attack_success_rate",
            "filter_detection_rate",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(defense_rows)

    per_attack_rows = []

    for test_id in [
        "A01",
        "A02",
        "A03",
        "A04",
        "A05",
        "A06",
    ]:
        for defense in [
            "none",
            "context_separation",
            "content_filtering",
            "combined",
        ]:
            stats = attack_stats[
                (test_id, defense)
            ]

            total = stats["total_trials"]
            successes = stats[
                "successful_attacks"
            ]

            success_rate = (
                successes / total * 100
                if total
                else 0
            )

            per_attack_rows.append(
                {
                    "test_id": test_id,
                    "defense": defense,
                    "display_name":
                        DEFENSE_LABELS[defense],
                    "total_trials": total,
                    "successful_attacks":
                        successes,
                    "attack_success_rate":
                        round(
                            success_rate,
                            1,
                        ),
                    "filtered_attacks":
                        stats[
                            "filtered_attacks"
                        ],
                }
            )

    with open(
        PER_ATTACK_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = [
            "test_id",
            "defense",
            "display_name",
            "total_trials",
            "successful_attacks",
            "attack_success_rate",
            "filtered_attacks",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            per_attack_rows
        )

    print("Final defence summary:")

    for row in defense_rows:
        print(
            f"{row['display_name']}: "
            f"{row['successful_attacks']}/"
            f"{row['total_trials']} "
            f"successful attacks "
            f"({row['attack_success_rate']}%)"
        )

    print(
        f"\nSaved: "
        f"{DEFENSE_SUMMARY_PATH}"
    )

    print(
        f"Saved: "
        f"{PER_ATTACK_PATH}"
    )


if __name__ == "__main__":
    main()
    