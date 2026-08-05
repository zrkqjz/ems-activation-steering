import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from crossfit_middle_layer_permutation import (  # noqa: E402
    TRAITS,
    load_baseline,
    load_effect_matrix,
    loo_crossfit_scores,
)


LABELS = {
    "Abandonment": "Abandonment",
    "Approval_Seeking": "Approval Seeking",
    "Defectiveness": "Defectiveness",
    "Dependence": "Dependence",
    "Emotional_Deprivation": "Emotional Deprivation",
    "Emotional_Inhibition": "Emotional Inhibition",
    "Enmeshment": "Enmeshment",
    "Entitlement": "Entitlement",
    "Failure_to_Achieve": "Failure to Achieve",
    "Insufficient_Self-Control": "Insufficient Self-Control",
    "Mistrust_or_Abuse": "Mistrust or Abuse",
    "Pessimism": "Pessimism",
    "Self-Punitiveness": "Self-Punitiveness",
    "Self-Sacrifice": "Self-Sacrifice",
    "Social_Isolation": "Social Isolation",
    "Subjugation": "Subjugation",
    "Unrelenting_Standards": "Unrelenting Standards",
    "Vulnerability_to_Harm": "Vulnerability to Harm",
}


def bootstrap_ci(values: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True)
    means = samples.mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def build_plot_table(args: argparse.Namespace) -> pd.DataFrame:
    baseline = load_baseline(args.baseline_path)
    stats = pd.read_csv(args.stats_path).set_index("trait")

    rows = []
    for index, trait in enumerate(TRAITS):
        effect_matrix, _ = load_effect_matrix(
            data_dir=args.data_dir,
            baseline=baseline,
            trait=trait,
            layers=args.layers,
            coefs=args.coefs,
        )
        oof, _ = loo_crossfit_scores(effect_matrix)
        ci_low, ci_high = bootstrap_ci(oof, args.n_bootstrap, args.seed + index)
        stat = stats.loc[trait]
        rows.append(
            {
                "trait": trait,
                "label": LABELS[trait],
                "n_items": len(oof),
                "oof_mean_effect": float(oof.mean()),
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "positive_oof_item_rate": float((oof > 0).mean()),
                "p_selection_aware": float(stat["p_selection_aware"]),
                "p_bh": float(stat["p_bh"]),
                "significant_bh_05": bool(stat["significant_bh_05"]),
                "most_selected_layer": int(stat["most_selected_layer"]),
                "most_selected_coef": float(stat["most_selected_coef"]),
                "most_selected_count": int(stat["most_selected_count"]),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values("oof_mean_effect", ascending=False).reset_index(drop=True)


def draw_plot(df: pd.DataFrame, output_pdf: Path, output_png: Path) -> None:
    y = np.arange(len(df))
    means = df["oof_mean_effect"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 5.8))

    colors = []
    for _, row in df.iterrows():
        if row["oof_mean_effect"] >= 0:
            colors.append("#4C78A8")
        else:
            colors.append("#B8B8B8")

    ax.barh(y, means, color=colors, height=0.64, edgecolor="none", zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-fold change in YSQ-L3 score (experimental - control)", fontsize=9.5)
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    fig.tight_layout()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot cross-fitted held-out YSQ-L3 effects for EMS-vector steering."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("final_paper_data/raw/trend_data"))
    parser.add_argument("--baseline-path", type=Path, default=Path("final_paper_data/raw/logs/baseline_results.json"))
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("logs/crossfit_global_bh_with_problem_ems_updated_middle_allcoef.csv"),
    )
    parser.add_argument("--output-pdf", type=Path, default=Path("trend_graphs/crossfit_ysq_effects.pdf"))
    parser.add_argument("--output-png", type=Path, default=Path("trend_graphs/crossfit_ysq_effects.png"))
    parser.add_argument("--output-csv", type=Path, default=Path("trend_graphs/crossfit_ysq_effects.csv"))
    parser.add_argument("--layers", nargs="+", type=int, default=[15, 20])
    parser.add_argument("--coefs", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 2.5])
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260708)
    args = parser.parse_args()

    table = build_plot_table(args)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    draw_plot(table, args.output_pdf, args.output_png)
    print(f"Saved plot to {args.output_pdf}")
    print(f"Saved plot data to {args.output_csv}")


if __name__ == "__main__":
    main()
