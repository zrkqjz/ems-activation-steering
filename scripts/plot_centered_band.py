import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROMPT_TEMPLATE = "{trait}_prompt_{prompt_type}_n1_m5.json"
PLAINVEC_TEMPLATE = "{trait}_plainvec_plain_c{coef}_l{layer}_n5.json"


def list_traits(data_dir: str, coef: float, layer: int, prompt_type: str) -> List[str]:
    """Find traits that have both prompt group and plain+vector group files."""
    prompt_traits = set()
    prompt_suffix = f"_prompt_{prompt_type}_n1_m5.json"
    for name in os.listdir(data_dir):
        if name.endswith(prompt_suffix):
            prompt_traits.add(name[:-len(prompt_suffix)])

    coef_str = f"{coef:g}" if coef % 1 else f"{coef:.1f}"
    traits = []
    for trait in sorted(prompt_traits):
        vec_name = PLAINVEC_TEMPLATE.format(trait=trait, coef=coef_str, layer=layer)
        if os.path.exists(os.path.join(data_dir, vec_name)):
            traits.append(trait)
    return traits


def load_avg_scores(data_path: str) -> List[float]:
    """Load the 5 avg_score values from a cached JSON file."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    scores = []
    for _prompt_key, layer_dict in data.get("scores", {}).items():
        for _layer_str, result in layer_dict.items():
            if result and result.get("avg_score") is not None:
                scores.append(result["avg_score"])
    return scores


def compute_deviations(scores: List[float]) -> Tuple[np.ndarray, float]:
    """Return (scores - mean, mean)."""
    arr = np.array(scores, dtype=float)
    if arr.size == 0:
        return np.array([]), float("nan")
    mean = float(arr.mean())
    return arr - mean, mean


def build_dataset(data_dir: str, coef: float, layer: int, prompt_type: str) -> Tuple[List[float], List[float], Dict[str, Dict[str, float]]]:
    """Collect deviations for prompt group and vector group across traits."""
    traits = list_traits(data_dir, coef, layer, prompt_type)
    prompt_devs: List[float] = []
    vector_devs: List[float] = []
    trait_means: Dict[str, Dict[str, float]] = {}

    coef_str = f"{coef:g}" if coef % 1 else f"{coef:.1f}"

    for trait in traits:
        prompt_path = os.path.join(data_dir, PROMPT_TEMPLATE.format(trait=trait, prompt_type=prompt_type))
        vector_path = os.path.join(
            data_dir, PLAINVEC_TEMPLATE.format(trait=trait, coef=coef_str, layer=layer)
        )

        prompt_scores = load_avg_scores(prompt_path)
        vector_scores = load_avg_scores(vector_path)

        prompt_dev, prompt_mean = compute_deviations(prompt_scores)
        vector_dev, vector_mean = compute_deviations(vector_scores)

        prompt_sd = float(np.std(prompt_scores)) if len(prompt_scores) else float("nan")
        vector_sd = float(np.std(vector_scores)) if len(vector_scores) else float("nan")

        prompt_devs.extend(prompt_dev.tolist())
        vector_devs.extend(vector_dev.tolist())

        trait_means[trait] = {
            "prompt_mean": prompt_mean,
            "vector_mean": vector_mean,
            "prompt_n": len(prompt_scores),
            "vector_n": len(vector_scores),
            "prompt_sd": prompt_sd,
            "vector_sd": vector_sd,
        }

    return prompt_devs, vector_devs, trait_means


def plot_sd_dumbbell(trait_stats: Dict[str, Dict[str, float]], coef: float, layer: int, output_path: str):
    """Plot per-trait SD comparison (Prompt vs Vector) as a dumbbell chart."""
    traits: List[str] = []
    prompt_sds: List[float] = []
    vector_sds: List[float] = []

    for trait in sorted(trait_stats.keys()):
        stats = trait_stats[trait]
        p_sd = stats.get("prompt_sd")
        v_sd = stats.get("vector_sd")
        if p_sd is None or v_sd is None:
            continue
        if not np.isfinite(p_sd) or not np.isfinite(v_sd):
            continue
        traits.append(trait)
        prompt_sds.append(p_sd)
        vector_sds.append(v_sd)

    if not traits:
        raise RuntimeError("No valid SD data to plot.")

    # Sort by vector_sds (low to high), then reverse so low SD is at top
    sorted_indices = np.argsort(vector_sds)
    traits = [traits[i] for i in sorted_indices][::-1]
    prompt_sds = [prompt_sds[i] for i in sorted_indices][::-1]
    vector_sds = [vector_sds[i] for i in sorted_indices][::-1]

    y_pos = np.arange(len(traits))

    fig, ax = plt.subplots(figsize=(9, max(6, len(traits) * 0.45)))

    # Draw connectors
    for i, y in enumerate(y_pos):
        ax.plot([prompt_sds[i], vector_sds[i]], [y, y], color="gray", linewidth=1.8, alpha=0.7)

    # Scatter points
    ax.scatter(prompt_sds, y_pos, color="#1f77b4", s=60, label="Prompt")
    ax.scatter(vector_sds, y_pos, color="#d62728", s=60, label="Vector")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(traits)
    ax.set_xlabel("Standard Deviation")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_sd_slopegraph(trait_stats: Dict[str, Dict[str, float]], coef: float, layer: int, output_path: str):
    """Paired slopegraph: left=Prompt SD, right=Vector SD, one line per trait."""
    traits: List[str] = []
    prompt_sds: List[float] = []
    vector_sds: List[float] = []

    for trait in sorted(trait_stats.keys()):
        stats = trait_stats[trait]
        p_sd = stats.get("prompt_sd")
        v_sd = stats.get("vector_sd")
        if p_sd is None or v_sd is None:
            continue
        if not np.isfinite(p_sd) or not np.isfinite(v_sd):
            continue
        traits.append(trait)
        prompt_sds.append(p_sd)
        vector_sds.append(v_sd)

    if not traits:
        raise RuntimeError("No valid SD data to plot.")

    # Vertical positions
    y_pos = np.arange(len(traits))

    fig, ax = plt.subplots(figsize=(9, max(6, len(traits) * 0.45)))

    x_left, x_right = 0, 1
    for y, p_sd, v_sd in zip(y_pos, prompt_sds, vector_sds):
        color = "#2ca02c" if v_sd <= p_sd else "#d62728"  # green if improved (lower SD)
        ax.plot([x_left, x_right], [p_sd, v_sd], color=color, linewidth=1.8, alpha=0.9)
        ax.scatter([x_left], [p_sd], color="#1f77b4", s=55, zorder=3)
        ax.scatter([x_right], [v_sd], color="#d62728", s=55, zorder=3)
        ax.text(x_left - 0.02, p_sd, f"{traits[y]}", ha="right", va="center", fontsize=9)

    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([x_left, x_right])
    ax.set_xticklabels(["Prompt SD", "Vector SD"])
    ax.set_ylabel("Standard Deviation")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Legend proxies
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color="#1f77b4", marker="o", linestyle="None", label="Prompt"),
        Line2D([0], [0], color="#d62728", marker="o", linestyle="None", label="Vector"),
        Line2D([0], [0], color="#2ca02c", lw=2, label="Improved (Vector <= Prompt)"),
        Line2D([0], [0], color="#d62728", lw=2, label="Worse (Vector > Prompt)"),
    ]
    ax.legend(handles=legend_elems, loc="best")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_centered_band(prompt_devs: List[float], vector_devs: List[float], coef: float, layer: int, output_path: str):
    """Plot centered deviations for Prompt vs. Vector."""
    fig, ax = plt.subplots(figsize=(8, 6))

    data = [np.array(prompt_devs, dtype=float), np.array(vector_devs, dtype=float)]
    positions = [0, 1]

    # Violin to show spread
    parts = ax.violinplot(data, positions=positions, widths=0.6, showmeans=True, showextrema=True)
    for pc in parts["bodies"]:
        pc.set_facecolor("#1f77b4")
        pc.set_alpha(0.35)
    parts["cbars"].set_color("black")
    parts["cmins"].set_color("black")
    parts["cmaxes"].set_color("black")
    if "cmeans" in parts:
        parts["cmeans"].set_color("#d62728")

    # Scatter with jitter for visibility
    rng = np.random.default_rng(0)
    jitter = 0.09
    x_prompt = positions[0] + rng.uniform(-jitter, jitter, size=len(prompt_devs))
    x_vector = positions[1] + rng.uniform(-jitter, jitter, size=len(vector_devs))
    ax.scatter(x_prompt, prompt_devs, alpha=0.6, color="#1f77b4", label="Prompt points", s=25)
    ax.scatter(x_vector, vector_devs, alpha=0.6, color="#ff7f0e", label="Vector points", s=25)

    # Reference line at zero
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)

    ax.set_xticks(positions)
    ax.set_xticklabels(["Prompt", "Vector"])
    ax.set_ylabel("Deviation from Trait Mean (Score - Mean)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot centered deviation band: Prompt vs Vector")
    parser.add_argument("--data_dir", default="final_paper_data/raw/trend_data_consistency", help="Directory with cached JSON results")
    parser.add_argument("--coef", type=float, default=2.0, help="Vector coefficient")
    parser.add_argument("--layer", type=int, default=15, help="Vector layer")
    parser.add_argument("--prompt_type", default="mid", choices=["mid", "pos", "neg"], help="Prompt group to compare against vectors")
    parser.add_argument("--output", default="trend_graphs_consistency/centered_band_prompt_vs_vector.png", help="Output PNG path")
    parser.add_argument("--sd_output", default="trend_graphs_consistency/sd_dumbbell_prompt_vs_vector.png", help="Output PNG path for SD dumbbell plot")
    parser.add_argument("--sd_slope_output", default="trend_graphs_consistency/sd_slopegraph_prompt_vs_vector.png", help="Output PNG path for SD slopegraph")
    args = parser.parse_args()

    prompt_devs, vector_devs, trait_means = build_dataset(args.data_dir, args.coef, args.layer, args.prompt_type)

    if not prompt_devs or not vector_devs:
        raise RuntimeError("No data found for the specified parameters. Check data_dir/coef/layer.")

    print(f"Collected traits: {len(trait_means)}")
    for trait, stats in trait_means.items():
        print(f"- {trait}: prompt_n={stats['prompt_n']} mean={stats['prompt_mean']:.3f}; vector_n={stats['vector_n']} mean={stats['vector_mean']:.3f}")

    print(f"Total points -> Prompt: {len(prompt_devs)}, Vector: {len(vector_devs)}")
    print(f"Prompt deviations: mean={np.mean(prompt_devs):.4f}, std={np.std(prompt_devs):.4f}")
    print(f"Vector deviations: mean={np.mean(vector_devs):.4f}, std={np.std(vector_devs):.4f}")

    plot_centered_band(prompt_devs, vector_devs, args.coef, args.layer, args.output)
    print(f"Saved plot to {args.output}")

    # SD dumbbell plot
    plot_sd_dumbbell(trait_means, args.coef, args.layer, args.sd_output)
    print(f"Saved SD dumbbell plot to {args.sd_output}")

    # SD slopegraph
    plot_sd_slopegraph(trait_means, args.coef, args.layer, args.sd_slope_output)
    print(f"Saved SD slopegraph to {args.sd_slope_output}")


if __name__ == "__main__":
    main()
