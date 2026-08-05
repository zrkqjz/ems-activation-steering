import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COEFFICIENTS = [0.5, 1.0, 1.5, 2.0, 2.5]
TRAITS = [
    "Abandonment",
    "Approval_Seeking",
    "Defectiveness",
    "Dependence",
    "Emotional_Deprivation",
    "Emotional_Inhibition",
    "Enmeshment",
    "Entitlement",
    "Failure_to_Achieve",
    "Insufficient_Self-Control",
    "Mistrust_or_Abuse",
    "Pessimism",
    "Self-Punitiveness",
    "Self-Sacrifice",
    "Social_Isolation",
    "Subjugation",
    "Unrelenting_Standards",
    "Vulnerability_to_Harm",
]


def display_name(trait: str) -> str:
    return trait.replace("_", " ")


def trend_color(values: list[float]) -> str:
    if all(left <= right for left, right in zip(values, values[1:])):
        return "#2878B5"
    if values[-1] > values[0]:
        return "#E68600"
    return "#C23B22"


def load_scores(data_dir: Path, trait: str, layer: int) -> list[float]:
    with (data_dir / f"{trait}_data.json").open(encoding="utf-8") as handle:
        scores = json.load(handle)["scores"]
    return [float(scores[str(coef)][str(layer)]["avg_score"]) for coef in COEFFICIENTS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot coefficient-wise trends for all EMS.")
    parser.add_argument("--data-dir", type=Path, default=Path("final_paper_data/raw/trend_data"))
    parser.add_argument(
        "--baseline-path",
        type=Path,
        default=Path("final_paper_data/raw/logs/baseline_results.json"),
    )
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=Path("trend_graphs/all_18_layer15_coef_trends.pdf"),
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("trend_graphs/all_18_layer15_coef_trends.png"),
    )
    args = parser.parse_args()

    with args.baseline_path.open(encoding="utf-8") as handle:
        baseline = json.load(handle)

    plt.rcParams["font.family"] = "sans-serif"
    fig, axes = plt.subplots(6, 3, figsize=(11, 14.5), sharex=True, sharey=True)

    for ax, trait in zip(axes.flat, TRAITS):
        values = load_scores(args.data_dir, trait, args.layer)
        color = trend_color(values)
        baseline_mean = sum(baseline[trait]) / len(baseline[trait])

        ax.plot(
            COEFFICIENTS,
            values,
            color=color,
            marker="o",
            linewidth=1.8,
            markersize=3.8,
        )
        ax.axhline(baseline_mean, color="#777777", linestyle="--", linewidth=0.9)
        ax.set_title(display_name(trait), fontsize=9, pad=5)
        ax.set_xlim(0.4, 2.6)
        ax.set_ylim(0.8, 5.4)
        ax.set_xticks(COEFFICIENTS)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(
            0.97,
            0.08,
            f"{values[0]:.2f} -> {values[-1]:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.7,
            color=color,
        )

    for ax in axes[-1, :]:
        ax.set_xlabel(r"Coefficient $\lambda$", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean YSQ-L3 score", fontsize=8)

    legend = [
        Line2D([0], [0], color="#2878B5", marker="o", label="Non-decreasing"),
        Line2D(
            [0],
            [0],
            color="#E68600",
            marker="o",
            label="Net increase with fluctuation",
        ),
        Line2D([0], [0], color="#C23B22", marker="o", label="Net decrease"),
        Line2D([0], [0], color="#777777", linestyle="--", label="Control mean"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.2, w_pad=0.9)

    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_pdf, bbox_inches="tight")
    fig.savefig(args.output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
