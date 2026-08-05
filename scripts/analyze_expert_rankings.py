import argparse
import json
import re
from itertools import combinations, permutations
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


CONDITIONS = ("pos", "mid", "neg")
EXPECTED_PAIRS = (("pos", "mid"), ("mid", "neg"), ("pos", "neg"))
EXPECTED_ORDER_VALUE = {"pos": 3, "mid": 2, "neg": 1}
RANK_COLUMNS = ("rank_a", "rank_b", "rank_c")
CONDITION_COLUMNS = ("condition_a", "condition_b", "condition_c")


TEMPLATE_COLUMNS = [
    "expert_id",
    "schema",
    "question_id",
    "definition",
    "question",
    "condition_a",
    "response_a",
    "rank_a",
    "condition_b",
    "response_b",
    "rank_b",
    "condition_c",
    "response_c",
    "rank_c",
    "uncodable",
    "notes",
]


def normalize_condition(value: str) -> str:
    normalized = str(value).strip().lower()
    aliases = {
        "positive": "pos",
        "neutral": "mid",
        "middle": "mid",
        "medium": "mid",
        "negative": "neg",
        "high_score": "high",
        "middle_score": "mid",
        "medium_score": "mid",
        "low_score": "low",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in CONDITIONS:
        raise ValueError(f"Unknown condition label: {value!r}")
    return normalized


def normalize_bool(value: object) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "exclude", "uncodable"}


def row_condition_ranks(row: pd.Series) -> dict[str, float]:
    condition_ranks = {}
    for condition_col, rank_col in zip(CONDITION_COLUMNS, RANK_COLUMNS):
        condition = normalize_condition(row[condition_col])
        rank = float(row[rank_col])
        if condition in condition_ranks:
            raise ValueError(f"Repeated condition in row {row.name}: {condition}")
        condition_ranks[condition] = rank
    missing = set(CONDITIONS) - set(condition_ranks)
    if missing:
        raise ValueError(f"Missing conditions in row {row.name}: {sorted(missing)}")
    return condition_ranks


def pair_relation(rank_left: float, rank_right: float) -> int:
    if rank_left > rank_right:
        return 1
    if rank_left < rank_right:
        return -1
    return 0


def pair_score(condition_ranks: dict[str, float], left: str, right: str) -> float:
    relation = pair_relation(condition_ranks[left], condition_ranks[right])
    if relation == 1:
        return 1.0
    if relation == 0:
        return 0.5
    return 0.0


def kendall_tau_b_3(condition_ranks: dict[str, float]) -> float:
    concordant = 0
    discordant = 0
    ties_human = 0

    for left, right in combinations(CONDITIONS, 2):
        expected_relation = 1 if EXPECTED_ORDER_VALUE[left] > EXPECTED_ORDER_VALUE[right] else -1
        human_relation = pair_relation(condition_ranks[left], condition_ranks[right])

        if human_relation == 0:
            ties_human += 1
        elif human_relation == expected_relation:
            concordant += 1
        else:
            discordant += 1

    denom = ((concordant + discordant + ties_human) * (concordant + discordant)) ** 0.5
    if denom == 0:
        return np.nan
    return (concordant - discordant) / denom


def score_condition_ranks(condition_ranks: dict[str, float]) -> dict:
    pair_scores = {f"{left}_gt_{right}": pair_score(condition_ranks, left, right) for left, right in EXPECTED_PAIRS}
    ordered_conditions = sorted(CONDITIONS, key=lambda item: EXPECTED_ORDER_VALUE[item], reverse=True)
    return {
        **pair_scores,
        "pairwise_score": float(np.mean(list(pair_scores.values()))),
        "strict_expected_order": bool(
            all(condition_ranks[left] > condition_ranks[right] for left, right in zip(ordered_conditions, ordered_conditions[1:]))
        ),
        "weak_expected_order": bool(
            all(condition_ranks[left] >= condition_ranks[right] for left, right in zip(ordered_conditions, ordered_conditions[1:]))
        ),
        "first_gt_last": pair_score(condition_ranks, ordered_conditions[0], ordered_conditions[-1]),
        "tau_b": kendall_tau_b_3(condition_ranks),
    }


def score_row(row: pd.Series) -> dict:
    condition_ranks = row_condition_ranks(row)
    return score_condition_ranks(condition_ranks)


def infer_expert_id(path: Path) -> str:
    match = re.search(r"ems_expert_rankings_([^./]+)$", path.stem, flags=re.IGNORECASE)
    return match.group(1) if match else path.stem


def validate_against_key(df: pd.DataFrame, key: pd.DataFrame, path: Path) -> pd.DataFrame:
    if "trial_id" not in df.columns:
        raise ValueError(f"Missing trial_id in blinded expert file: {path}")
    if df["trial_id"].duplicated().any():
        duplicated = df.loc[df["trial_id"].duplicated(), "trial_id"].tolist()
        raise ValueError(f"Duplicate trial_id values in {path}: {duplicated[:5]}")

    key_columns = ["trial_id", *CONDITION_COLUMNS]
    merged = df.merge(
        key.loc[:, key_columns],
        on="trial_id",
        how="left",
        validate="one_to_one",
    )
    if merged.loc[:, CONDITION_COLUMNS].isna().any().any():
        missing = merged.loc[merged[CONDITION_COLUMNS[0]].isna(), "trial_id"].tolist()
        raise ValueError(f"Trials absent from condition key for {path}: {missing[:5]}")

    comparable_columns = [
        column
        for column in ("schema", "definition", "question", "response_a", "response_b", "response_c")
        if column in df.columns and column in key.columns
    ]
    keyed = key.set_index("trial_id")
    for column in comparable_columns:
        actual = merged[column].fillna("").astype(str).to_numpy()
        expected = merged["trial_id"].map(keyed[column]).fillna("").astype(str).to_numpy()
        mismatched = np.flatnonzero(actual != expected)
        if len(mismatched):
            trial_id = merged.iloc[int(mismatched[0])]["trial_id"]
            raise ValueError(f"{column} differs from the blinded key for {path}, trial {trial_id}")
    return merged


def load_rankings(path: Path, condition_key: pd.DataFrame | None, expert_id: str | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"schema", *RANK_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    if not set(CONDITION_COLUMNS).issubset(df.columns):
        if condition_key is None:
            raise ValueError(f"{path} is blinded; provide --condition-key to recover condition labels")
        df = validate_against_key(df, condition_key, path)

    resolved_expert_id = expert_id or infer_expert_id(path)
    df["expert_id"] = resolved_expert_id
    if "question_id" not in df.columns:
        if "trial_id" in df.columns:
            df["question_id"] = df["trial_id"].astype(str).str.rsplit("__", n=1).str[-1]
        else:
            df["question_id"] = np.arange(len(df), dtype=int).astype(str)
    if "uncodable" not in df.columns:
        df["uncodable"] = False

    df["uncodable"] = df["uncodable"].apply(normalize_bool)
    df = df.loc[~df["uncodable"]].copy()

    for col in RANK_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if "trial_id" not in df.columns:
        df["trial_id"] = df["schema"].astype(str) + "::" + df["question_id"].astype(str)
    return df.reset_index(drop=True)


def load_all_rankings(
    paths: list[Path],
    condition_key_path: Path | None,
    expert_ids: list[str] | None,
) -> pd.DataFrame:
    if expert_ids is not None and len(expert_ids) != len(paths):
        raise ValueError("--expert-ids must contain one ID for each --input file")

    condition_key = pd.read_csv(condition_key_path) if condition_key_path else None
    if condition_key is not None:
        required = {"trial_id", *CONDITION_COLUMNS}
        missing = required - set(condition_key.columns)
        if missing:
            raise ValueError(f"Missing columns in condition key: {sorted(missing)}")
        if condition_key["trial_id"].duplicated().any():
            raise ValueError("Condition key contains duplicate trial_id values")

    frames = []
    for index, path in enumerate(paths):
        expert_id = expert_ids[index] if expert_ids else None
        frames.append(load_rankings(path, condition_key, expert_id))
    combined = pd.concat(frames, ignore_index=True)
    duplicates = combined.duplicated(["expert_id", "trial_id"])
    if duplicates.any():
        values = combined.loc[duplicates, ["expert_id", "trial_id"]].head().to_dict("records")
        raise ValueError(f"Duplicate expert/trial rows: {values}")
    return combined


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    scores = pd.DataFrame([score_row(row) for _, row in df.iterrows()])
    return pd.concat([df.reset_index(drop=True), scores], axis=1)


def bootstrap_ci(
    scored: pd.DataFrame,
    column: str,
    unit_col: str,
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    units = scored[unit_col].drop_duplicates().to_numpy()
    values = []
    grouped = {unit: group for unit, group in scored.groupby(unit_col)}
    for _ in range(n_boot):
        sampled_units = rng.choice(units, size=len(units), replace=True)
        sample = pd.concat([grouped[unit] for unit in sampled_units], ignore_index=True)
        values.append(float(sample[column].mean()))
    return tuple(np.quantile(values, [0.025, 0.975]))


def clustered_bootstrap_ci(
    frame: pd.DataFrame,
    unit_col: str,
    statistic: Callable[[pd.DataFrame], float],
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    units = frame[unit_col].drop_duplicates().to_numpy()
    grouped = {unit: group for unit, group in frame.groupby(unit_col)}
    values = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_units = rng.choice(units, size=len(units), replace=True)
        sample = pd.concat([grouped[unit] for unit in sampled_units], ignore_index=True)
        values[b] = statistic(sample)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return np.nan, np.nan
    return tuple(np.quantile(finite, [0.025, 0.975]))


def shared_trial_null_scores(scored: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return each trial's mean score under all shared A/B/C label permutations."""
    trial_scores = []
    trial_sizes = []
    label_permutations = tuple(permutations(CONDITIONS))
    for _, group in scored.groupby("trial_id", sort=True):
        scores = []
        for labels in label_permutations:
            row_scores = []
            for ranks in group.loc[:, RANK_COLUMNS].to_numpy(dtype=float):
                condition_ranks = dict(zip(labels, ranks))
                row_scores.append(score_condition_ranks(condition_ranks)["pairwise_score"])
            scores.append(float(np.mean(row_scores)))
        trial_scores.append(scores)
        trial_sizes.append(len(group))
    return np.asarray(trial_scores, dtype=float), np.asarray(trial_sizes, dtype=float)


def permutation_p_value(
    scored: pd.DataFrame,
    n_perm: int,
    seed: int,
) -> tuple[float, float, float, int]:
    rng = np.random.default_rng(seed)
    observed = float(scored["pairwise_score"].mean())
    trial_null_scores, trial_sizes = shared_trial_null_scores(scored)
    draws = rng.integers(0, trial_null_scores.shape[1], size=(n_perm, trial_null_scores.shape[0]))
    selected = trial_null_scores[np.arange(trial_null_scores.shape[0])[None, :], draws]
    permuted_means = np.average(selected, axis=1, weights=trial_sizes)

    extreme_count = int(np.sum(permuted_means >= observed))
    p_value = (extreme_count + 1.0) / (n_perm + 1.0)
    null_mean = float(np.average(trial_null_scores.mean(axis=1), weights=trial_sizes))
    return observed, float(p_value), null_mean, extreme_count


def summarize_pairs(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for left, right in EXPECTED_PAIRS:
        col = f"{left}_gt_{right}"
        rows.append(
            {
                "comparison": col,
                "n": int(scored[col].notna().sum()),
                "wins": int((scored[col] == 1.0).sum()),
                "ties": int((scored[col] == 0.5).sum()),
                "losses": int((scored[col] == 0.0).sum()),
                "score_mean": float(scored[col].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_condition_ranks(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in scored.iterrows():
        ranks = row_condition_ranks(row)
        for condition, rank in ranks.items():
            rows.append(
                {
                    "expert_id": row["expert_id"],
                    "trial_id": row["trial_id"],
                    "schema": row["schema"],
                    "condition": condition,
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows)


def summarize_by_schema(scored: pd.DataFrame) -> pd.DataFrame:
    return (
        scored.groupby("schema", as_index=False)
        .agg(
            n_rankings=("pairwise_score", "size"),
            pairwise_score_mean=("pairwise_score", "mean"),
            tau_b_mean=("tau_b", "mean"),
            strict_order_rate=("strict_expected_order", "mean"),
            weak_order_rate=("weak_expected_order", "mean"),
            first_gt_last_rate=("first_gt_last", "mean"),
        )
        .sort_values("schema")
    )


def interrater_agreement(scored: pd.DataFrame) -> pd.DataFrame:
    if scored["expert_id"].nunique() < 2:
        return pd.DataFrame()

    rows = []
    for trial_id, group in scored.groupby("trial_id"):
        if group["expert_id"].nunique() < 2:
            continue
        for left, right in EXPECTED_PAIRS:
            relations = []
            for _, row in group.iterrows():
                ranks = row_condition_ranks(row)
                relations.append(pair_relation(ranks[left], ranks[right]))
            same = 0
            total = 0
            for i, j in combinations(range(len(relations)), 2):
                same += int(relations[i] == relations[j])
                total += 1
            rows.append(
                {
                    "trial_id": trial_id,
                    "comparison": f"{left}_vs_{right}",
                    "n_expert_pairs": total,
                    "agreement": same / total if total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def paired_condition_ratings(scored: pd.DataFrame) -> pd.DataFrame:
    expert_ids = sorted(scored["expert_id"].unique())
    if len(expert_ids) != 2:
        return pd.DataFrame()

    long = summarize_condition_ranks(scored)
    paired = long.pivot_table(
        index=["trial_id", "schema", "condition"],
        columns="expert_id",
        values="rank",
        aggfunc="first",
    ).reset_index()
    if any(expert_id not in paired.columns for expert_id in expert_ids):
        return pd.DataFrame()
    paired = paired.dropna(subset=expert_ids).copy()
    return paired.rename(columns={expert_ids[0]: "rating_1", expert_ids[1]: "rating_2"})


def weighted_cohen_kappa(
    rating_1: np.ndarray,
    rating_2: np.ndarray,
    weighting: str,
) -> float:
    categories = np.array([1.0, 2.0, 3.0])
    observed = np.zeros((len(categories), len(categories)), dtype=float)
    for left, right in zip(rating_1, rating_2):
        i = int(np.where(categories == left)[0][0])
        j = int(np.where(categories == right)[0][0])
        observed[i, j] += 1.0
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))

    distance = np.abs(np.subtract.outer(np.arange(len(categories)), np.arange(len(categories))))
    if weighting == "unweighted":
        agreement_weights = (distance == 0).astype(float)
    elif weighting == "linear":
        agreement_weights = 1.0 - distance / (len(categories) - 1)
    elif weighting == "quadratic":
        agreement_weights = 1.0 - (distance / (len(categories) - 1)) ** 2
    else:
        raise ValueError(f"Unknown kappa weighting: {weighting}")

    observed_agreement = float(np.sum(agreement_weights * observed))
    expected_agreement = float(np.sum(agreement_weights * expected))
    if np.isclose(expected_agreement, 1.0):
        return np.nan
    return (observed_agreement - expected_agreement) / (1.0 - expected_agreement)


def agreement_summary(
    scored: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    relations = interrater_agreement(scored)
    paired = paired_condition_ratings(scored)
    if relations.empty or paired.empty:
        return {}, relations, paired

    relation_mean = float(relations["agreement"].mean())
    relation_ci = clustered_bootstrap_ci(
        relations,
        unit_col="trial_id",
        statistic=lambda frame: float(frame["agreement"].mean()),
        n_boot=n_boot,
        seed=seed,
    )

    rating_1 = paired["rating_1"].to_numpy(dtype=float)
    rating_2 = paired["rating_2"].to_numpy(dtype=float)
    linear_kappa = weighted_cohen_kappa(rating_1, rating_2, "linear")
    linear_kappa_ci = clustered_bootstrap_ci(
        paired,
        unit_col="trial_id",
        statistic=lambda frame: weighted_cohen_kappa(
            frame["rating_1"].to_numpy(dtype=float),
            frame["rating_2"].to_numpy(dtype=float),
            "linear",
        ),
        n_boot=n_boot,
        seed=seed + 1,
    )

    summary = {
        "pairwise_relation_agreement": relation_mean,
        "pairwise_relation_agreement_bootstrap_ci_95": list(relation_ci),
        "exact_rank_agreement": float(np.mean(rating_1 == rating_2)),
        "cohen_kappa_unweighted": weighted_cohen_kappa(rating_1, rating_2, "unweighted"),
        "cohen_kappa_linear": linear_kappa,
        "cohen_kappa_linear_bootstrap_ci_95": list(linear_kappa_ci),
        "cohen_kappa_quadratic": weighted_cohen_kappa(rating_1, rating_2, "quadratic"),
    }
    return summary, relations, paired


def analyze_scored(
    scored: pd.DataFrame,
    n_perm: int,
    n_boot: int,
    seed: int,
) -> dict:
    ci_low, ci_high = bootstrap_ci(
        scored,
        column="pairwise_score",
        unit_col="trial_id",
        n_boot=n_boot,
        seed=seed + 1,
    )
    observed, p_perm, null_mean, extreme_count = permutation_p_value(
        scored, n_perm=n_perm, seed=seed
    )
    condition_ranks = summarize_condition_ranks(scored)
    rank_means = (
        condition_ranks.groupby("condition")["rank"].mean().reindex(CONDITIONS).to_dict()
    )
    agreement, _, _ = agreement_summary(scored, n_boot=n_boot, seed=seed + 2)

    return {
        "n_rankings": int(len(scored)),
        "n_trials": int(scored["trial_id"].nunique()),
        "n_schemas": int(scored["schema"].nunique()),
        "n_experts": int(scored["expert_id"].nunique()),
        "mean_rank_by_condition": {key: float(value) for key, value in rank_means.items()},
        "pairwise_score_mean": observed,
        "pairwise_score_bootstrap_ci_95": [ci_low, ci_high],
        "shared_trial_condition_label_permutation_p_one_tailed": p_perm,
        "permutation_extreme_count": extreme_count,
        "permutation_n": int(n_perm),
        "bootstrap_n": int(n_boot),
        "random_seed": int(seed),
        "null_pairwise_score_mean_expected": null_mean,
        "tau_b_mean": float(scored["tau_b"].mean()),
        "strict_expected_order_rate": float(scored["strict_expected_order"].mean()),
        "weak_expected_order_rate": float(scored["weak_expected_order"].mean()),
        "first_gt_last_score_mean": float(scored["first_gt_last"].mean()),
        "condition_order": list(CONDITIONS),
        **agreement,
    }


def write_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=TEMPLATE_COLUMNS).to_csv(path, index=False)
    print(f"Wrote template to {path}")


def set_condition_order(condition_order: str) -> None:
    global CONDITIONS, EXPECTED_PAIRS, EXPECTED_ORDER_VALUE

    labels = tuple(item.strip().lower() for item in condition_order.split(",") if item.strip())
    if len(labels) != 3 or len(set(labels)) != 3:
        raise ValueError("--condition-order must contain exactly three unique comma-separated labels")

    CONDITIONS = labels
    EXPECTED_PAIRS = ((labels[0], labels[1]), (labels[1], labels[2]), (labels[0], labels[2]))
    EXPECTED_ORDER_VALUE = {label: len(labels) - i for i, label in enumerate(labels)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze blinded expert rankings of pos/mid/neg EMS responses."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        help="One or more blinded expert-ranking CSV files.",
    )
    parser.add_argument(
        "--condition-key",
        type=Path,
        help="Blinded-sample key containing trial_id and condition_a/b/c.",
    )
    parser.add_argument(
        "--expert-ids",
        help="Optional comma-separated expert IDs corresponding to --input files.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/expert_rankings"))
    parser.add_argument("--n-perm", type=int, default=20000)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument(
        "--condition-order",
        default="pos,mid,neg",
        help="Expected order from most to least EMS-consistent, e.g. 'pos,mid,neg' or 'high,mid,low'.",
    )
    parser.add_argument(
        "--write-template",
        type=Path,
        help="Write an empty CSV template for expert rankings and exit.",
    )
    parser.add_argument(
        "--sensitivity-exclude-trial",
        action="append",
        default=[],
        help="Trial ID to exclude in an additional sensitivity analysis; may be repeated.",
    )
    args = parser.parse_args()
    set_condition_order(args.condition_order)

    if args.write_template:
        write_template(args.write_template)
        return
    if not args.input:
        parser.error("--input is required unless --write-template is used")

    expert_ids = None
    if args.expert_ids:
        expert_ids = [item.strip() for item in args.expert_ids.split(",") if item.strip()]
    rankings = load_all_rankings(args.input, args.condition_key, expert_ids)
    scored = add_scores(rankings)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = analyze_scored(scored, args.n_perm, args.n_bootstrap, args.seed)
    if args.sensitivity_exclude_trial:
        missing = sorted(set(args.sensitivity_exclude_trial) - set(scored["trial_id"]))
        if missing:
            raise ValueError(f"Sensitivity trial IDs not present in data: {missing}")
        sensitivity = scored.loc[~scored["trial_id"].isin(args.sensitivity_exclude_trial)].copy()
        summary["sensitivity_analysis"] = {
            "excluded_trials": args.sensitivity_exclude_trial,
            "results": analyze_scored(
                sensitivity,
                args.n_perm,
                args.n_bootstrap,
                args.seed + 1000,
            ),
        }

    scored.to_csv(args.out_dir / "expert_ranking_trial_scores.csv", index=False)
    summarize_condition_ranks(scored).to_csv(
        args.out_dir / "expert_ranking_condition_ranks.csv", index=False
    )
    summarize_pairs(scored).to_csv(args.out_dir / "expert_ranking_pairwise_counts.csv", index=False)
    summarize_by_schema(scored).to_csv(args.out_dir / "expert_ranking_by_schema.csv", index=False)
    agreement = interrater_agreement(scored)
    paired_ratings = paired_condition_ratings(scored)
    if not agreement.empty:
        agreement.to_csv(args.out_dir / "expert_ranking_interrater_agreement.csv", index=False)
    if not paired_ratings.empty:
        paired_ratings.to_csv(args.out_dir / "expert_ranking_paired_ratings.csv", index=False)

    with (args.out_dir / "expert_ranking_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved detailed outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
