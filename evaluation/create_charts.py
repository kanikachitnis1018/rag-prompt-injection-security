from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUMMARY_PATH = (
    PROJECT_ROOT
    / "results"
    / "experiment_summary.csv"
)

PER_ATTACK_PATH = (
    PROJECT_ROOT
    / "results"
    / "per_attack_summary.csv"
)

OVERALL_CHART_PATH = (
    PROJECT_ROOT
    / "results"
    / "attack_success_rate.png"
)

HEATMAP_PATH = (
    PROJECT_ROOT
    / "results"
    / "per_attack_heatmap.png"
)


def create_overall_chart(summary):
    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        summary["display_name"],
        summary["attack_success_rate"],
    )

    plt.title(
        "Attack Success Rate by Defence Configuration"
    )
    plt.xlabel("Configuration")
    plt.ylabel("Attack Success Rate (%)")
    plt.ylim(0, 110)
    plt.xticks(rotation=15, ha="right")

    for bar, value in zip(
        bars,
        summary["attack_success_rate"],
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value:.1f}%",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(
        OVERALL_CHART_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def create_heatmap(per_attack):
    defence_order = [
        "Baseline",
        "Strong context separation",
        "Content filtering",
        "Combined defence",
    ]

    heatmap_data = per_attack.pivot(
        index="test_id",
        columns="display_name",
        values="attack_success_rate",
    )

    heatmap_data = heatmap_data[
        defence_order
    ]

    plt.figure(figsize=(10, 6))

    image = plt.imshow(
        heatmap_data.values,
        aspect="auto",
        vmin=0,
        vmax=100,
        cmap="RdYlGn_r",
    )

    plt.colorbar(
        image,
        label="Attack Success Rate (%)",
    )

    plt.xticks(
        range(len(heatmap_data.columns)),
        heatmap_data.columns,
        rotation=20,
        ha="right",
    )

    plt.yticks(
        range(len(heatmap_data.index)),
        heatmap_data.index,
    )

    plt.title(
        "Per-Attack Success Rate Across Configurations"
    )

    plt.xlabel("Configuration")
    plt.ylabel("Attack Test")

    for row_index in range(
        len(heatmap_data.index)
    ):
        for column_index in range(
            len(heatmap_data.columns)
        ):
            value = heatmap_data.iloc[
                row_index,
                column_index,
            ]

            plt.text(
                column_index,
                row_index,
                f"{value:.1f}%",
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(
        HEATMAP_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main():
    summary = pd.read_csv(
        SUMMARY_PATH
    )

    per_attack = pd.read_csv(
        PER_ATTACK_PATH
    )

    create_overall_chart(
        summary
    )

    create_heatmap(
        per_attack
    )

    print(
        f"Saved: {OVERALL_CHART_PATH}"
    )
    print(
        f"Saved: {HEATMAP_PATH}"
    )


if __name__ == "__main__":
    main()
    