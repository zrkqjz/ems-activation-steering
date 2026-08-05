import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def load_baseline_scores(baseline_path: Path) -> dict[str, list[float]]:
    with baseline_path.open("r", encoding="utf-8") as f:
        baseline = json.load(f)

    missing_traits = sorted(set(TRAITS) - set(baseline))
    if missing_traits:
        raise ValueError(f"Missing baseline traits: {missing_traits}")
    return {trait: [float(x) for x in baseline[trait]] for trait in TRAITS}


def load_trait_effects(data_dir: Path, baseline: dict[str, list[float]], traits: list[str]) -> pd.DataFrame:
    rows = []
    for trait in traits:
        path = data_dir / f"{trait}_data.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing trend data: {path}")

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        baseline_scores = np.array(baseline[trait], dtype=float)
        for coef_str, layer_dict in data.get("scores", {}).items():
            for layer_str, result in layer_dict.items():
                scores = result.get("scores") if isinstance(result, dict) else None
                if scores is None:
                    continue
                exp_scores = np.array(scores, dtype=float)
                if len(exp_scores) != len(baseline_scores):
                    raise ValueError(
                        f"Score length mismatch for {trait}, coef={coef_str}, layer={layer_str}: "
                        f"baseline={len(baseline_scores)}, experimental={len(exp_scores)}"
                    )
                diff_scores = exp_scores - baseline_scores
                diff_sd = diff_scores.std(ddof=1)
                rows.append(
                    {
                        "trait": trait,
                        "coef": float(coef_str),
                        "layer": int(layer_str),
                        "baseline_mean": float(baseline_scores.mean()),
                        "experimental_mean": float(exp_scores.mean()),
                        "mean_effect": float(diff_scores.mean()),
                        "sd_effect": float(diff_sd),
                        "cohen_dz": float(diff_scores.mean() / diff_sd) if diff_sd > 0 else np.nan,
                        "n_items": int(len(diff_scores)),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No valid effect scores found in {data_dir}")
    return df


def aggregate_cells(df: pd.DataFrame) -> pd.DataFrame:
    cell_summary = (
        df.groupby(["coef", "layer"])
        .agg(
            mean_effect=("mean_effect", "mean"),
            sem_effect=("mean_effect", "sem"),
            mean_cohen_dz=("cohen_dz", "mean"),
            n_traits=("trait", "nunique"),
            total_items=("n_items", "sum"),
        )
        .reset_index()
    )
    cell_summary["ci95_effect"] = 1.96 * cell_summary["sem_effect"]
    return cell_summary


def plot_aggregate(
    cell_summary: pd.DataFrame,
    output_dir: Path,
    file_prefix: str,
) -> None:
    layers = sorted(cell_summary["layer"].unique())
    coefs = sorted(cell_summary["coef"].unique())
    heatmap = (
        cell_summary.pivot(index="coef", columns="layer", values="mean_effect")
        .reindex(index=coefs, columns=layers)
        .to_numpy()
    )

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

    fig, ax_heat = plt.subplots(figsize=(7.9, 5.7), constrained_layout=True)
    max_abs = np.nanmax(np.abs(heatmap))
    im = ax_heat.imshow(
        heatmap,
        cmap="RdBu_r",
        vmin=-max_abs,
        vmax=max_abs,
        aspect="auto",
        interpolation="nearest",
    )
    ax_heat.set_xticks(np.arange(len(layers)), [str(layer) for layer in layers])
    ax_heat.set_yticks(np.arange(len(coefs)), [f"{coef:g}" for coef in coefs])
    ax_heat.set_xlabel("Intervention layer", fontsize=12)
    ax_heat.set_ylabel(r"Coefficient $\lambda$", fontsize=12)
    ax_heat.tick_params(axis="both", labelsize=10, direction="in")

    for i, coef in enumerate(coefs):
        for j, layer in enumerate(layers):
            value = heatmap[i, j]
            if np.isnan(value):
                continue
            color = "white" if abs(value) > 0.65 * max_abs else "black"
            ax_heat.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.5, color=color)

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
    cbar.set_label("Mean YSQ score change vs. control", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{file_prefix}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(output_dir / f"{file_prefix}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot aggregate layer-by-coefficient steering effects across EMS.")
    parser.add_argument("--data-dir", type=Path, default=Path("final_paper_data/raw/trend_data"))
    parser.add_argument("--baseline-path", type=Path, default=Path("final_paper_data/raw/logs/baseline_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("trend_graphs"))
    parser.add_argument(
        "--max-control-mean",
        type=float,
        default=None,
        help="Optional upper bound on trait-level control mean before aggregation.",
    )
    args = parser.parse_args()

    baseline = load_baseline_scores(args.baseline_path)
    selected_traits = TRAITS
    file_prefix = "aggregate_layer_coef_effect"
    if args.max_control_mean is not None:
        selected_traits = [
            trait
            for trait in TRAITS
            if float(np.mean(np.array(baseline[trait], dtype=float))) <= args.max_control_mean
        ]
        if not selected_traits:
            raise ValueError(f"No traits have control mean <= {args.max_control_mean:g}")
        file_prefix = f"aggregate_layer_coef_effect_control_le_{args.max_control_mean:g}".replace(".", "p")

    trait_effects = load_trait_effects(args.data_dir, baseline, selected_traits)
    cell_summary = aggregate_cells(trait_effects)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trait_effects.to_csv(args.output_dir / f"{file_prefix}_trait_effects.csv", index=False)
    cell_summary.to_csv(args.output_dir / f"{file_prefix}_cells.csv", index=False)
    plot_aggregate(cell_summary, args.output_dir, file_prefix=file_prefix)

    best = cell_summary.sort_values("mean_effect", ascending=False).iloc[0]
    print(f"Included traits ({len(selected_traits)}): {', '.join(selected_traits)}")
    print(f"Saved aggregate effect figure to {args.output_dir / f'{file_prefix}.pdf'}")
    print(
        "Highest aggregate cell: "
        f"layer={int(best['layer'])}, lambda={best['coef']:g}, "
        f"mean_effect={best['mean_effect']:.3f}, n_traits={int(best['n_traits'])}"
    )


if __name__ == "__main__":
    main()
