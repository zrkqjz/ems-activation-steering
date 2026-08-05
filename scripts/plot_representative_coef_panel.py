import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_TRAITS = [
    "Defectiveness",
    "Entitlement",
    "Approval_Seeking",
    "Emotional_Inhibition",
    "Failure_to_Achieve",
    "Self-Sacrifice",
]

LABELS = {
    "Approval_Seeking": "Approval Seeking",
    "Defectiveness": "Defectiveness",
    "Emotional_Inhibition": "Emotional Inhibition",
    "Entitlement": "Entitlement",
    "Failure_to_Achieve": "Failure to Achieve",
    "Self-Sacrifice": "Self-Sacrifice",
}


def load_scores(data_dir: Path, trait: str, layer: int) -> tuple[list[float], list[float]]:
    path = data_dir / f"{trait}_data.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    coefs = []
    scores = []
    for coef_key in sorted(data["scores"], key=float):
        cell = data["scores"][coef_key].get(str(layer))
        if not cell:
            continue
        coefs.append(float(coef_key))
        scores.append(float(cell["avg_score"]))
    return coefs, scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a compact coefficient-wise panel for Fig. 4.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ysq_data/parameter_grid"))
    parser.add_argument("--output-pdf", type=Path, default=Path("outputs/figures/representative_coef_layer15.pdf"))
    parser.add_argument("--output-png", type=Path, default=Path("outputs/figures/representative_coef_layer15.png"))
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--traits", nargs="+", default=DEFAULT_TRAITS)
    args = parser.parse_args()

    plt.rcParams["font.family"] = "sans-serif"
    fig, ax = plt.subplots(figsize=(5.8, 3.6))

    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#6B6B6B", "#E45756"]
    markers = ["o", "s", "^", "D", "P", "X"]

    for index, trait in enumerate(args.traits):
        coefs, scores = load_scores(args.data_dir, trait, args.layer)
        ax.plot(
            coefs,
            scores,
            marker=markers[index % len(markers)],
            color=colors[index % len(colors)],
            linewidth=1.8,
            markersize=4.5,
            label=LABELS.get(trait, trait.replace("_", " ")),
        )

    ax.set_xlabel(r"Coefficient $\lambda$", fontsize=9)
    ax.set_ylabel("Mean YSQ-L3 score", fontsize=9)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylim(1.0, 5.5)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False,
        fontsize=7.1,
        handlelength=1.8,
        columnspacing=1.0,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_pdf, bbox_inches="tight")
    fig.savefig(args.output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.output_pdf}")


if __name__ == "__main__":
    main()
