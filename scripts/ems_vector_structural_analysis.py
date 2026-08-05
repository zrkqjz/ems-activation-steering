import argparse
import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)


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
    "Self-Punitiveness",
    "Self-Sacrifice",
    "Social_Isolation",
    "Subjugation",
    "Unrelenting_Standards",
    "Vulnerability_to_Harm",
    "Pessimism",
]

CATEGORIES = {
    "Disconnection & Rejection": [
        "Abandonment",
        "Mistrust_or_Abuse",
        "Emotional_Deprivation",
        "Defectiveness",
        "Social_Isolation",
    ],
    "Impaired Autonomy & Performance": [
        "Dependence",
        "Vulnerability_to_Harm",
        "Enmeshment",
        "Failure_to_Achieve",
    ],
    "Impaired Limits": [
        "Entitlement",
        "Insufficient_Self-Control",
    ],
    "Other-Directedness": [
        "Subjugation",
        "Self-Sacrifice",
        "Approval_Seeking",
    ],
    "Overvigilance & Inhibition": [
        "Pessimism",
        "Emotional_Inhibition",
        "Unrelenting_Standards",
        "Self-Punitiveness",
    ],
}

DOMAIN_COLORS = {
    "Disconnection & Rejection": "#4C78A8",
    "Impaired Autonomy & Performance": "#F58518",
    "Impaired Limits": "#54A24B",
    "Other-Directedness": "#B279A2",
    "Overvigilance & Inhibition": "#E45756",
}

CLUSTER_MARKERS = {
    1: "o",
    2: "s",
    3: "^",
    4: "D",
    5: "v",
}

DOMAIN_ABBREVIATIONS = {
    "Disconnection & Rejection": "D/R",
    "Impaired Autonomy & Performance": "IAP",
    "Impaired Limits": "IL",
    "Other-Directedness": "OD",
    "Overvigilance & Inhibition": "O/I",
}

TRAIT_ABBREVIATIONS = {
    "Abandonment": "AB",
    "Approval_Seeking": "AS",
    "Defectiveness": "DF",
    "Dependence": "DP",
    "Emotional_Deprivation": "ED",
    "Emotional_Inhibition": "EI",
    "Enmeshment": "EM",
    "Entitlement": "ET",
    "Failure_to_Achieve": "FA",
    "Insufficient_Self-Control": "ISC",
    "Mistrust_or_Abuse": "MA",
    "Self-Punitiveness": "SP",
    "Self-Sacrifice": "SS",
    "Social_Isolation": "SI",
    "Subjugation": "SB",
    "Unrelenting_Standards": "US",
    "Vulnerability_to_Harm": "VH",
    "Pessimism": "PE",
}


def display_trait(trait: str) -> str:
    return trait.replace("_", " ").replace("Self-Control", "Self-Control")


def abbreviate_trait(trait: str) -> str:
    return TRAIT_ABBREVIATIONS[trait]


def theory_ordered_traits() -> list[str]:
    return [trait for traits in CATEGORIES.values() for trait in traits]


def domain_color_strip(ordered_traits: list[str], domains: dict[str, str]) -> np.ndarray:
    return np.array(
        [
            tuple(int(DOMAIN_COLORS[domains[trait]].lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
            for trait in ordered_traits
        ]
    )


def trait_domains() -> dict[str, str]:
    out = {}
    for domain, traits in CATEGORIES.items():
        for trait in traits:
            out[trait] = domain
    missing = sorted(set(TRAITS) - set(out))
    if missing:
        raise ValueError(f"Missing domain labels: {missing}")
    return out


def load_torch_tensor_from_zip_bytes(blob: bytes) -> np.ndarray:
    # The saved EMS vectors are simple torch tensors serialized as zip archives:
    # one float32 storage with tensor shape 29 x 3584. Reading the raw storage
    # avoids requiring torch only for this structural analysis.
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        data_name = next(name for name in zf.namelist() if "/data/0" in name)
        raw = zf.read(data_name)
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size % 3584 != 0:
        raise ValueError(f"Unexpected vector storage size: {arr.size}")
    return arr.reshape(arr.size // 3584, 3584)


def load_vectors(tar_path: Path, layer: int) -> np.ndarray:
    vectors = []
    with tarfile.open(tar_path, "r:gz") as tar:
        members = {member.name: member for member in tar.getmembers()}
        for trait in TRAITS:
            member_name = f"persona_vectors/Qwen2.5-7B-Instruct/{trait}_response_avg_diff.pt"
            if member_name not in members:
                raise FileNotFoundError(member_name)
            file_obj = tar.extractfile(members[member_name])
            if file_obj is None:
                raise FileNotFoundError(member_name)
            tensor = load_torch_tensor_from_zip_bytes(file_obj.read())
            vectors.append(tensor[layer])
    return np.vstack(vectors).astype(float)


def cosine_similarity(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / norms
    return normalized @ normalized.T


def make_distance(similarity: np.ndarray) -> np.ndarray:
    distance = 1.0 - similarity
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    return distance


def plot_clustered_heatmap(
    similarity: np.ndarray,
    distance: np.ndarray,
    link: np.ndarray,
    domains: dict[str, str],
    output_path: Path,
    *,
    show_title: bool = True,
    annotate_cells: bool = True,
) -> list[int]:
    leaves = dendrogram(link, no_plot=True)["leaves"]
    ordered_sim = similarity[np.ix_(leaves, leaves)]
    ordered_traits = [TRAITS[i] for i in leaves]
    ordered_domains = [domains[trait] for trait in ordered_traits]

    fig = plt.figure(figsize=(11.5, 10.8))
    if show_title:
        fig.suptitle("Data-driven hierarchical clustering of EMS vectors", fontsize=14, fontweight="bold", y=0.995)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        width_ratios=[0.20, 0.80],
        height_ratios=[0.22, 0.035, 0.745],
        wspace=0.02,
        hspace=0.02,
    )
    ax_dend = fig.add_subplot(gs[0, 1])
    dendrogram(link, ax=ax_dend, color_threshold=None, no_labels=True)
    ax_dend.set_xticks([])
    ax_dend.set_yticks([])
    for spine in ax_dend.spines.values():
        spine.set_visible(False)

    ax_domain = fig.add_subplot(gs[1, 1])
    domain_rgb = np.array(
        [
            tuple(int(DOMAIN_COLORS[domain].lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
            for domain in ordered_domains
        ]
    )
    ax_domain.imshow(domain_rgb[np.newaxis, :, :], aspect="auto")
    ax_domain.set_xticks([])
    ax_domain.set_yticks([])
    for spine in ax_domain.spines.values():
        spine.set_visible(False)

    ax_heat = fig.add_subplot(gs[2, 1])
    im = ax_heat.imshow(ordered_sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax_heat.set_xticks(range(len(ordered_traits)), [display_trait(t) for t in ordered_traits], rotation=45, ha="right")
    ax_heat.set_yticks(range(len(ordered_traits)), [display_trait(t) for t in ordered_traits])
    ax_heat.tick_params(labelsize=8)
    if annotate_cells:
        for i in range(len(ordered_traits)):
            for j in range(len(ordered_traits)):
                ax_heat.text(j, i, f"{ordered_sim[i, j]:.2f}", ha="center", va="center", fontsize=6)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.02)
    cbar.set_label("Cosine similarity", fontsize=9)

    ax_legend = fig.add_subplot(gs[:, 0])
    ax_legend.axis("off")
    legend_y = 0.92
    ax_legend.text(0, legend_y, "Young domains", fontsize=10, fontweight="bold", va="top")
    legend_y -= 0.06
    for domain, color in DOMAIN_COLORS.items():
        ax_legend.add_patch(plt.Rectangle((0, legend_y - 0.018), 0.08, 0.028, color=color, transform=ax_legend.transAxes))
        ax_legend.text(0.11, legend_y, domain, fontsize=8, va="center", transform=ax_legend.transAxes)
        legend_y -= 0.055

    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return leaves


def plot_main_text_structural_figure(
    similarity: np.ndarray,
    link: np.ndarray,
    domains: dict[str, str],
    output_path: Path,
) -> list[int]:
    theory_traits = theory_ordered_traits()
    theory_idx = [TRAITS.index(trait) for trait in theory_traits]
    theory_sim = similarity[np.ix_(theory_idx, theory_idx)]

    leaves = dendrogram(link, no_plot=True)["leaves"]
    cluster_traits = [TRAITS[i] for i in leaves]
    cluster_sim = similarity[np.ix_(leaves, leaves)]

    fig = plt.figure(figsize=(13.2, 5.7))
    gs = fig.add_gridspec(
        nrows=3,
        ncols=4,
        width_ratios=[0.35, 0.02, 0.62, 0.025],
        height_ratios=[0.25, 0.04, 0.71],
        wspace=0.12,
        hspace=0.04,
    )

    ax_theory_title = fig.add_subplot(gs[0, 0])
    ax_theory_title.axis("off")
    ax_theory_title.text(0, 0.60, "(a) Theory-ordered heatmap", fontsize=10.5, fontweight="bold", va="center")

    ax_theory_strip = fig.add_subplot(gs[1, 0])
    ax_theory_strip.imshow(domain_color_strip(theory_traits, domains)[np.newaxis, :, :], aspect="auto")
    ax_theory_strip.set_xticks([])
    ax_theory_strip.set_yticks([])
    for spine in ax_theory_strip.spines.values():
        spine.set_visible(False)

    ax_theory = fig.add_subplot(gs[2, 0])
    im = ax_theory.imshow(theory_sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax_theory.set_xticks([])
    ax_theory.set_yticks(range(len(theory_traits)), [abbreviate_trait(trait) for trait in theory_traits])
    ax_theory.tick_params(labelsize=7, length=0)
    ax_theory.set_xlabel("Young-domain order", fontsize=8, labelpad=4)
    ax_theory.set_ylabel("EMS", fontsize=8, labelpad=2)

    ax_dend = fig.add_subplot(gs[0, 2])
    dendrogram(link, ax=ax_dend, color_threshold=None, no_labels=True)
    ax_dend.set_title("(b) Data-driven hierarchical clustering", loc="left", fontsize=10.5, fontweight="bold", pad=2)
    ax_dend.set_xticks([])
    ax_dend.set_yticks([])
    for spine in ax_dend.spines.values():
        spine.set_visible(False)

    ax_cluster_strip = fig.add_subplot(gs[1, 2])
    ax_cluster_strip.imshow(domain_color_strip(cluster_traits, domains)[np.newaxis, :, :], aspect="auto")
    ax_cluster_strip.set_xticks([])
    ax_cluster_strip.set_yticks([])
    for spine in ax_cluster_strip.spines.values():
        spine.set_visible(False)

    ax_cluster = fig.add_subplot(gs[2, 2])
    im = ax_cluster.imshow(cluster_sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax_cluster.set_xticks([])
    ax_cluster.set_yticks(range(len(cluster_traits)), [display_trait(trait) for trait in cluster_traits])
    ax_cluster.tick_params(labelsize=7.5, length=0)
    ax_cluster.set_xlabel("Clustered EMS order", fontsize=8, labelpad=4)

    cax = fig.add_subplot(gs[2, 3])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Cosine similarity", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300, pad_inches=0.02)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300, pad_inches=0.02)
    plt.close(fig)
    return leaves


def plot_fig6_heatmap_and_k5_clusters(
    similarity: np.ndarray,
    link: np.ndarray,
    domains: dict[str, str],
    cluster_labels: np.ndarray,
    output_path: Path,
) -> None:
    theory_traits = theory_ordered_traits()
    theory_idx = [TRAITS.index(trait) for trait in theory_traits]
    theory_sim = similarity[np.ix_(theory_idx, theory_idx)]

    fig = plt.figure(figsize=(7.55, 4.25))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[0.52, 0.48],
        height_ratios=[0.84, 0.16],
        wspace=0.18,
        hspace=0.06,
    )

    ax_heat = fig.add_subplot(gs[0, 0])
    im = ax_heat.imshow(theory_sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax_heat.set_title("(a) Theory-ordered cosine similarity", loc="left", fontsize=9.2, fontweight="bold", pad=5)
    ax_heat.set_xticks(range(len(theory_traits)), [abbreviate_trait(trait) for trait in theory_traits], rotation=90)
    ax_heat.set_yticks(range(len(theory_traits)), [display_trait(trait) for trait in theory_traits])
    ax_heat.tick_params(axis="x", labelsize=6.2, length=0)
    ax_heat.tick_params(axis="y", labelsize=5.9, length=0)
    boundaries = np.cumsum([len(traits) for traits in CATEGORIES.values()])[:-1] - 0.5
    for boundary in boundaries:
        ax_heat.axhline(boundary, color="white", lw=1.1)
        ax_heat.axvline(boundary, color="white", lw=1.1)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.048, pad=0.025)
    cbar.set_label("Cosine similarity", fontsize=7.0, labelpad=3)
    cbar.ax.tick_params(labelsize=6.2)

    ax_clusters = fig.add_subplot(gs[0, 1])
    ax_clusters.set_xlim(0, 1)
    ax_clusters.set_ylim(0, 1)
    ax_clusters.axis("off")
    ax_clusters.text(
        0,
        0.995,
        "(b) Final k=5 hierarchical clusters",
        fontsize=9.2,
        fontweight="bold",
        va="top",
        transform=ax_clusters.transAxes,
    )

    leaves = dendrogram(link, no_plot=True)["leaves"]
    leaf_rank = {TRAITS[index]: rank for rank, index in enumerate(leaves)}

    def cluster_sort_key(trait: str, cluster_traits: list[str]) -> tuple[int, int]:
        domains_in_leaf_order = []
        for ordered_trait in sorted(cluster_traits, key=lambda item: leaf_rank[item]):
            domain = domains[ordered_trait]
            if domain not in domains_in_leaf_order:
                domains_in_leaf_order.append(domain)
        return domains_in_leaf_order.index(domains[trait]), leaf_rank[trait]

    cluster_to_traits = {
        cluster: sorted(
            [trait for trait, label in zip(TRAITS, cluster_labels) if int(label) == cluster],
            key=lambda trait: cluster_sort_key(
                trait,
                [item for item, label in zip(TRAITS, cluster_labels) if int(label) == cluster],
            ),
        )
        for cluster in sorted(set(int(label) for label in cluster_labels))
    }

    def draw_cluster_list(y_top: float, cluster: int, traits: list[str]) -> float:
        row_h = 0.040
        y = y_top
        for row, trait in enumerate(traits):
            if row == 0:
                ax_clusters.text(
                    0.02,
                    y,
                    f"C{cluster}",
                    fontsize=8.6,
                    fontweight="bold",
                    va="center",
                    transform=ax_clusters.transAxes,
                )
            ax_clusters.add_patch(
                plt.Rectangle(
                    (0.14, y - 0.010),
                    0.020,
                    0.020,
                    facecolor=DOMAIN_COLORS[domains[trait]],
                    edgecolor="none",
                    transform=ax_clusters.transAxes,
                    clip_on=False,
                )
            )
            ax_clusters.text(
                0.175,
                y,
                display_trait(trait),
                fontsize=7.2,
                va="center",
                transform=ax_clusters.transAxes,
            )
            y -= row_h
        return y

    y = 0.90
    for cluster in [1, 2, 3, 4, 5]:
        y = draw_cluster_list(y, cluster, cluster_to_traits[cluster])
        if cluster < 5:
            separator_y = y - 0.014
            ax_clusters.plot(
                [0.02, 0.92],
                [separator_y, separator_y],
                color="#dddddd",
                lw=0.6,
                transform=ax_clusters.transAxes,
                clip_on=False,
            )
            y -= 0.040

    ax_legend = fig.add_subplot(gs[1, :])
    ax_legend.axis("off")
    ax_legend.text(0.02, 0.66, "Young domain:", fontsize=7.4, fontweight="bold", va="center", transform=ax_legend.transAxes)
    legend_items = [
        ("Disconnection/Rejection", "Disconnection & Rejection"),
        ("Impaired Autonomy/Performance", "Impaired Autonomy & Performance"),
        ("Impaired Limits", "Impaired Limits"),
        ("Other-Directedness", "Other-Directedness"),
        ("Overvigilance/Inhibition", "Overvigilance & Inhibition"),
    ]
    x_positions = [0.17, 0.44, 0.75, 0.17, 0.44]
    y_positions = [0.66, 0.66, 0.66, 0.25, 0.25]
    for (label, domain), x, y in zip(legend_items, x_positions, y_positions):
        ax_legend.add_patch(
            plt.Rectangle(
                (x, y - 0.09),
                0.018,
                0.18,
                facecolor=DOMAIN_COLORS[domain],
                edgecolor="none",
                transform=ax_legend.transAxes,
                clip_on=False,
            )
        )
        ax_legend.text(x + 0.025, y, label, fontsize=7.0, va="center", transform=ax_legend.transAxes)

    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300, pad_inches=0.02)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300, pad_inches=0.02)
    plt.close(fig)


def plot_horizontal_dendrogram(
    link: np.ndarray,
    domains: dict[str, str],
    cluster_labels: np.ndarray,
    output_path: Path,
) -> list[int]:
    leaves = dendrogram(link, no_plot=True)["leaves"]
    ordered_traits = [TRAITS[i] for i in leaves]
    y_positions = np.arange(len(ordered_traits)) * 10 + 5
    merge_distances = link[:, 2]
    cut_distance = (merge_distances[len(TRAITS) - 5 - 1] + merge_distances[len(TRAITS) - 5]) / 2

    fig = plt.figure(figsize=(6.4, 5.4))

    ax_tree = fig.add_axes([0.02, 0.22, 0.48, 0.72])
    dendrogram(
        link,
        ax=ax_tree,
        orientation="right",
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#4a4a4a",
        link_color_func=lambda _: "#4a4a4a",
    )
    ax_tree.set_xticks([])
    ax_tree.set_yticks([])
    ax_tree.axvline(cut_distance, color="#6f6f6f", lw=1.35, ls="--")
    ax_tree.text(
        cut_distance,
        1.015,
        "cut for k = 5",
        transform=ax_tree.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#555555",
        clip_on=False,
    )
    ax_tree.invert_xaxis()
    ax_tree.invert_yaxis()
    for spine in ax_tree.spines.values():
        spine.set_visible(False)

    y_limits = ax_tree.get_ylim()

    ax_domain = fig.add_axes([0.52, 0.22, 0.045, 0.72])
    ax_domain.set_xlim(0, 1)
    ax_domain.set_ylim(y_limits)
    ax_domain.axis("off")
    ax_domain.text(0.5, 1.01, "Domain", fontsize=8.8, ha="center", va="bottom", transform=ax_domain.transAxes)
    for y, trait in zip(y_positions, ordered_traits):
        domain = domains[trait]
        ax_domain.add_patch(plt.Rectangle((0.18, y - 3.0), 0.64, 6.0, color=DOMAIN_COLORS[domain]))

    ax_labels = fig.add_axes([0.58, 0.22, 0.31, 0.72])
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(y_limits)
    ax_labels.axis("off")
    for y, trait in zip(y_positions, ordered_traits):
        ax_labels.text(0.0, y, display_trait(trait), fontsize=9.4, va="center")

    ax_cluster = fig.add_axes([0.92, 0.22, 0.045, 0.72])
    ax_cluster.set_xlim(0, 1)
    ax_cluster.set_ylim(y_limits)
    ax_cluster.axis("off")
    ax_cluster.text(0.5, 1.01, "Cluster", fontsize=8.8, ha="center", va="bottom", transform=ax_cluster.transAxes)
    for y, trait_idx in zip(y_positions, leaves):
        cluster = int(cluster_labels[trait_idx])
        ax_cluster.scatter(
            [0.5],
            [y],
            marker=CLUSTER_MARKERS[cluster],
            s=46,
            color="#4f4f4f",
            linewidths=0.8,
        )

    ax_legend = fig.add_axes([0.04, 0.035, 0.92, 0.115])
    ax_legend.axis("off")
    ax_legend.text(0.0, 0.72, "Young domain:", fontsize=8.2, fontweight="bold", va="center", transform=ax_legend.transAxes)
    legend_items = [
        ("Disconnection/Rejection", "Disconnection & Rejection", 0.18, 0.72),
        ("Impaired Autonomy/Performance", "Impaired Autonomy & Performance", 0.47, 0.72),
        ("Impaired Limits", "Impaired Limits", 0.81, 0.72),
        ("Other-Directedness", "Other-Directedness", 0.18, 0.33),
        ("Overvigilance/Inhibition", "Overvigilance & Inhibition", 0.47, 0.33),
    ]
    for label, domain, legend_x, legend_y in legend_items:
        ax_legend.add_patch(
            plt.Rectangle(
                (legend_x, legend_y - 0.12),
                0.018,
                0.23,
                color=DOMAIN_COLORS[domain],
                transform=ax_legend.transAxes,
                clip_on=False,
            )
        )
        ax_legend.text(
            legend_x + 0.023,
            legend_y,
            label,
            fontsize=7.9,
            va="center",
            transform=ax_legend.transAxes,
        )

    ax_legend.text(0.0, -0.08, "Data-driven cluster:", fontsize=8.2, fontweight="bold", va="center", transform=ax_legend.transAxes)
    cluster_x = 0.22
    for cluster in range(1, 6):
        ax_legend.scatter(
            [cluster_x + 0.009],
            [-0.08],
            marker=CLUSTER_MARKERS[cluster],
            s=44,
            color="#4f4f4f",
            linewidths=0.8,
            transform=ax_legend.transAxes,
            clip_on=False,
        )
        ax_legend.text(
            cluster_x + 0.023,
            -0.08,
            f"C{cluster}",
            fontsize=7.8,
            va="center",
            transform=ax_legend.transAxes,
        )
        cluster_x += 0.085

    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300, pad_inches=0.01)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300, pad_inches=0.01)
    plt.close(fig)
    return leaves


def plot_embedding(
    coords: np.ndarray,
    domains: dict[str, str],
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.3, 6.8), constrained_layout=True)
    for domain in CATEGORIES:
        indices = [i for i, trait in enumerate(TRAITS) if domains[trait] == domain]
        ax.scatter(coords[indices, 0], coords[indices, 1], s=64, color=DOMAIN_COLORS[domain], label=domain)
    for i, trait in enumerate(TRAITS):
        ax.annotate(display_trait(trait), (coords[i, 0], coords[i, 1]), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
    ax.axvline(0, color="#d0d0d0", lw=0.8, zorder=0)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def labels_from_domains(domains: dict[str, str]) -> list[int]:
    domain_to_id = {domain: i for i, domain in enumerate(CATEGORIES)}
    return [domain_to_id[domains[trait]] for trait in TRAITS]


def compare_linkage_methods(distance: np.ndarray, vectors: np.ndarray, domain_labels: list[int]) -> list[dict]:
    normalized_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    condensed = squareform(distance, checks=False)
    rows = []
    for method in ["single", "complete", "average"]:
        method_link = linkage(condensed, method=method)
        labels = fcluster(method_link, t=5, criterion="maxclust")
        rows.append(
            {
                "method": method,
                "adjusted_rand_index": float(adjusted_rand_score(domain_labels, labels)),
                "normalized_mutual_information": float(normalized_mutual_info_score(domain_labels, labels)),
                "silhouette": float(silhouette_score(distance, labels, metric="precomputed")),
                "cluster_sizes": [int(np.sum(labels == cluster)) for cluster in sorted(set(labels))],
            }
        )

    ward_link = linkage(normalized_vectors, method="ward")
    ward_labels = fcluster(ward_link, t=5, criterion="maxclust")
    rows.append(
        {
            "method": "ward_on_normalized_vectors",
            "adjusted_rand_index": float(adjusted_rand_score(domain_labels, ward_labels)),
            "normalized_mutual_information": float(normalized_mutual_info_score(domain_labels, ward_labels)),
            "silhouette": float(silhouette_score(distance, ward_labels, metric="precomputed")),
            "cluster_sizes": [int(np.sum(ward_labels == cluster)) for cluster in sorted(set(ward_labels))],
        }
    )
    return rows


def mean_within_similarity(similarity: np.ndarray, labels: list[int]) -> float:
    values = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if labels[i] == labels[j]:
                values.append(similarity[i, j])
    return float(np.mean(values))


def permutation_test_domain_alignment(
    similarity: np.ndarray,
    domain_labels: list[int],
    n_permutations: int,
    random_seed: int,
) -> dict:
    rng = np.random.default_rng(random_seed)
    labels = np.array(domain_labels)
    observed = mean_within_similarity(similarity, labels.tolist())
    null = np.empty(n_permutations, dtype=float)

    for i in range(n_permutations):
        permuted = rng.permutation(labels)
        null[i] = mean_within_similarity(similarity, permuted.tolist())

    p_value = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return {
        "statistic": "mean within-domain cosine similarity",
        "observed": float(observed),
        "n_permutations": int(n_permutations),
        "p_value_greater": float(p_value),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_95_percentile": float(np.quantile(null, 0.95)),
        "null_99_percentile": float(np.quantile(null, 0.99)),
    }


def plot_permutation_null(permutation: dict, output_path: Path) -> None:
    # Recreate the null distribution from the CSV written in main.
    null_path = output_path.with_name("domain_permutation_null.csv")
    null = np.loadtxt(null_path, delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.hist(null, bins=40, color="#b8c7df", edgecolor="white")
    ax.axvline(permutation["observed"], color="#c23b22", lw=2.2, label="Observed Young domains")
    ax.axvline(permutation["null_95_percentile"], color="#444444", lw=1.4, ls="--", label="Null 95th percentile")
    ax.set_xlabel("Mean within-domain cosine similarity")
    ax.set_ylabel("Permutation count")
    ax.set_title("Permutation test for Young-domain alignment", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Data-driven structural analyses of EMS vectors.")
    parser.add_argument("--tar-path", type=Path, default=Path("data/vectors/persona_vector.tar.gz"))
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ems_vector_structure"))
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    domains = trait_domains()
    domain_labels = labels_from_domains(domains)

    vectors = load_vectors(args.tar_path, args.layer)
    similarity = cosine_similarity(vectors)
    distance = make_distance(similarity)
    condensed = squareform(distance, checks=False)
    link = linkage(condensed, method="average")
    cluster_labels = fcluster(link, t=5, criterion="maxclust")
    linkage_comparison = compare_linkage_methods(distance, vectors, domain_labels)
    rng = np.random.default_rng(args.random_seed)
    labels_array = np.array(domain_labels)
    observed_within = mean_within_similarity(similarity, domain_labels)
    null = np.empty(args.n_permutations, dtype=float)
    for i in range(args.n_permutations):
        null[i] = mean_within_similarity(similarity, rng.permutation(labels_array).tolist())
    permutation = {
        "statistic": "mean within-domain cosine similarity",
        "observed": float(observed_within),
        "n_permutations": int(args.n_permutations),
        "p_value_greater": float((np.sum(null >= observed_within) + 1) / (args.n_permutations + 1)),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_95_percentile": float(np.quantile(null, 0.95)),
        "null_99_percentile": float(np.quantile(null, 0.99)),
    }

    normalized_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    pca = PCA(n_components=2, random_state=0)
    pca_coords = pca.fit_transform(normalized_vectors)
    try:
        mds = MDS(
            n_components=2,
            metric="precomputed",
            init="random",
            random_state=0,
            normalized_stress="auto",
            n_init=16,
        )
    except TypeError:
        mds = MDS(n_components=2, dissimilarity="precomputed", init="random", random_state=0, n_init=16)
    mds_coords = mds.fit_transform(distance)

    leaves = plot_clustered_heatmap(
        similarity,
        distance,
        link,
        domains,
        args.output_dir / "ems_vector_hierarchical_clustering",
    )
    plot_main_text_structural_figure(
        similarity,
        link,
        domains,
        args.output_dir / "fig6_structural_analysis_main",
    )
    plot_horizontal_dendrogram(
        link,
        domains,
        cluster_labels,
        args.output_dir / "fig6_horizontal_dendrogram",
    )
    plot_fig6_heatmap_and_k5_clusters(
        similarity,
        link,
        domains,
        cluster_labels,
        args.output_dir / "fig6_heatmap_k5_clusters",
    )
    plot_clustered_heatmap(
        similarity,
        distance,
        link,
        domains,
        args.output_dir / "ems_vector_hierarchical_clustering_paper",
        show_title=False,
        annotate_cells=False,
    )
    plot_embedding(
        mds_coords,
        domains,
        "Metric MDS of EMS vector distances",
        "MDS 1",
        "MDS 2",
        args.output_dir / "ems_vector_mds",
    )
    plot_embedding(
        pca_coords,
        domains,
        "PCA of normalized EMS vectors",
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
        args.output_dir / "ems_vector_pca",
    )

    ari = adjusted_rand_score(domain_labels, cluster_labels)
    nmi = normalized_mutual_info_score(domain_labels, cluster_labels)
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(domain_labels, cluster_labels)
    domain_silhouette = silhouette_score(distance, domain_labels, metric="precomputed")
    cluster_silhouette = silhouette_score(distance, cluster_labels, metric="precomputed")
    stress = getattr(mds, "stress_", None)

    summary = {
        "layer": args.layer,
        "n_traits": len(TRAITS),
        "linkage": "average",
        "distance": "1 - cosine similarity",
        "cluster_count": 5,
        "adjusted_rand_index_vs_young_domains": float(ari),
        "normalized_mutual_information_vs_young_domains": float(nmi),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "young_domain_silhouette": float(domain_silhouette),
        "hierarchical_cluster_silhouette": float(cluster_silhouette),
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "mds_stress": float(stress) if stress is not None else None,
        "linkage_method_comparison": linkage_comparison,
        "domain_label_permutation_test": permutation,
        "dendrogram_order": [TRAITS[i] for i in leaves],
        "clusters": {
            str(cluster): [TRAITS[i] for i, label in enumerate(cluster_labels) if label == cluster]
            for cluster in sorted(set(cluster_labels))
        },
    }
    (args.output_dir / "ems_vector_structural_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (args.output_dir / "ems_vector_coordinates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["trait", "domain", "cluster", "mds1", "mds2", "pc1", "pc2"],
        )
        writer.writeheader()
        for i, trait in enumerate(TRAITS):
            writer.writerow(
                {
                    "trait": trait,
                    "domain": domains[trait],
                    "cluster": int(cluster_labels[i]),
                    "mds1": float(mds_coords[i, 0]),
                    "mds2": float(mds_coords[i, 1]),
                    "pc1": float(pca_coords[i, 0]),
                    "pc2": float(pca_coords[i, 1]),
                }
            )

    np.savetxt(args.output_dir / "ems_vector_cosine_similarity_matrix.csv", similarity, delimiter=",")
    np.savetxt(
        args.output_dir / "domain_permutation_null.csv",
        null,
        delimiter=",",
        header="mean_within_similarity",
        comments="",
    )
    plot_permutation_null(permutation, args.output_dir / "domain_permutation_test")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
