import argparse
import itertools
import json
from pathlib import Path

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


def load_baseline(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {trait: np.asarray(scores, dtype=float) for trait, scores in data.items()}


def load_effect_matrix(
    data_dir: Path,
    baseline: dict[str, np.ndarray],
    trait: str,
    layers: list[int],
    coefs: list[float] | None,
) -> tuple[np.ndarray, list[dict]]:
    path = data_dir / f"{trait}_data.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    base = baseline[trait]
    columns = []
    params = []
    available_coefs = sorted(float(value) for value in data["scores"].keys())
    use_coefs = available_coefs if coefs is None else coefs

    for layer in layers:
        for coef in use_coefs:
            coef_key = str(coef)
            layer_key = str(layer)
            if coef_key not in data["scores"] or layer_key not in data["scores"][coef_key]:
                raise ValueError(f"Missing parameter cell for {trait}: coef={coef}, layer={layer}")
            scores = np.asarray(data["scores"][coef_key][layer_key]["scores"], dtype=float)
            if len(scores) != len(base):
                raise ValueError(
                    f"Length mismatch for {trait}, coef={coef}, layer={layer}: "
                    f"baseline={len(base)}, scores={len(scores)}"
                )
            columns.append(scores - base)
            params.append({"layer": layer, "coef": coef})

    return np.column_stack(columns), params


def loo_crossfit_scores(effect_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_items = effect_matrix.shape[0]
    total_by_param = effect_matrix.sum(axis=0)
    calibration_means = (total_by_param[None, :] - effect_matrix) / (n_items - 1)
    selected_param = np.argmax(calibration_means, axis=1)
    oof = effect_matrix[np.arange(n_items), selected_param]
    return oof, selected_param


def permuted_loo_mean(effect_matrix: np.ndarray, signs: np.ndarray) -> float:
    signed = effect_matrix * signs[:, None]
    oof, _ = loo_crossfit_scores(signed)
    return float(oof.mean())


def exact_sign_matrix(n_items: int, batch_size: int):
    iterator = itertools.product((-1.0, 1.0), repeat=n_items)
    while True:
        batch = list(itertools.islice(iterator, batch_size))
        if not batch:
            break
        yield np.asarray(batch, dtype=float)


def permutation_test(
    effect_matrix: np.ndarray,
    observed_mean: float,
    exact_max_n: int,
    n_mc: int,
    batch_size: int,
    seed: int,
) -> dict:
    n_items = effect_matrix.shape[0]
    exceed = 0
    total = 0

    if n_items <= exact_max_n:
        method = "exact"
        for sign_batch in exact_sign_matrix(n_items, batch_size):
            for signs in sign_batch:
                perm_mean = permuted_loo_mean(effect_matrix, signs)
                exceed += int(perm_mean >= observed_mean)
            total += len(sign_batch)
        p_value = exceed / total
    else:
        method = "monte_carlo"
        rng = np.random.default_rng(seed)
        for start in range(0, n_mc, batch_size):
            current = min(batch_size, n_mc - start)
            sign_batch = rng.choice([-1.0, 1.0], size=(current, n_items))
            for signs in sign_batch:
                perm_mean = permuted_loo_mean(effect_matrix, signs)
                exceed += int(perm_mean >= observed_mean)
            total += current
        p_value = (exceed + 1.0) / (total + 1.0)

    return {
        "permutation_method": method,
        "n_permutations": int(total),
        "n_exceeding_observed": int(exceed),
        "p_selection_aware": float(p_value),
    }


def summarize_selection(selected_param: np.ndarray, params: list[dict]) -> dict:
    counts = pd.Series(selected_param).value_counts().sort_index()
    best_index = int(counts.idxmax())
    return {
        "most_selected_layer": params[best_index]["layer"],
        "most_selected_coef": params[best_index]["coef"],
        "most_selected_count": int(counts.loc[best_index]),
        "selection_entropy": float(
            -sum((count / len(selected_param)) * np.log2(count / len(selected_param)) for count in counts)
        ),
        "selection_counts": {
            f"L{params[int(index)]['layer']}_coef{params[int(index)]['coef']}": int(count)
            for index, count in counts.items()
        },
    }


def adjust_pvalues_bh(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    n_tests = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * n_tests / np.arange(1, n_tests + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def adjust_pvalues_holm(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    n_tests = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * np.arange(n_tests, 0, -1)
    adjusted_ranked = np.maximum.accumulate(adjusted_ranked)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def analyze_trait(
    data_dir: Path,
    baseline: dict[str, np.ndarray],
    trait: str,
    layers: list[int],
    coefs: list[float] | None,
    exact_max_n: int,
    n_mc: int,
    batch_size: int,
    seed: int,
) -> dict:
    effect_matrix, params = load_effect_matrix(data_dir, baseline, trait, layers, coefs)
    oof, selected_param = loo_crossfit_scores(effect_matrix)
    observed_mean = float(oof.mean())
    observed_median = float(np.median(oof))
    positive_items = int((oof > 0).sum())
    nonnegative_items = int((oof >= 0).sum())
    perm = permutation_test(
        effect_matrix=effect_matrix,
        observed_mean=observed_mean,
        exact_max_n=exact_max_n,
        n_mc=n_mc,
        batch_size=batch_size,
        seed=seed,
    )
    selection = summarize_selection(selected_param, params)
    return {
        "trait": trait,
        "n_items": int(effect_matrix.shape[0]),
        "n_candidate_params": int(effect_matrix.shape[1]),
        "candidate_layers": ",".join(str(layer) for layer in layers),
        "candidate_coefs": ",".join(str(param["coef"]) for param in params[: len(set(p["coef"] for p in params))]),
        "oof_mean_effect": observed_mean,
        "oof_median_effect": observed_median,
        "positive_oof_items": positive_items,
        "nonnegative_oof_items": nonnegative_items,
        "positive_oof_item_rate": positive_items / len(oof),
        "nonnegative_oof_item_rate": nonnegative_items / len(oof),
        **perm,
        **selection,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Selection-aware leave-one-item-out sign-flip test restricted to middle layers."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ysq_data/parameter_grid"))
    parser.add_argument("--baseline-path", type=Path, default=Path("data/ysq_data/baseline_results.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/crossfit_middle_layer_permutation.csv"))
    parser.add_argument("--details", type=Path, default=Path("outputs/crossfit_middle_layer_selection_counts.json"))
    parser.add_argument("--layers", nargs="+", type=int, default=[15, 20])
    parser.add_argument("--coefs", nargs="+", type=float)
    parser.add_argument("--exact-max-n", type=int, default=20)
    parser.add_argument("--n-mc", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260707)
    args = parser.parse_args()

    baseline = load_baseline(args.baseline_path)
    rows = []
    details = {}
    for trait_index, trait in enumerate(TRAITS):
        result = analyze_trait(
            data_dir=args.data_dir,
            baseline=baseline,
            trait=trait,
            layers=args.layers,
            coefs=args.coefs,
            exact_max_n=args.exact_max_n,
            n_mc=args.n_mc,
            batch_size=args.batch_size,
            seed=args.seed + trait_index,
        )
        details[trait] = result.pop("selection_counts")
        rows.append(result)
        print(
            f"{trait}: mean={result['oof_mean_effect']:.3f}, "
            f"p={result['p_selection_aware']:.6g}, "
            f"selected=L{result['most_selected_layer']}/coef{result['most_selected_coef']}",
            flush=True,
        )

    out = pd.DataFrame(rows)
    out["p_bh"] = adjust_pvalues_bh(out["p_selection_aware"].to_numpy())
    out["p_holm"] = adjust_pvalues_holm(out["p_selection_aware"].to_numpy())
    out["significant_bh_05"] = out["p_bh"] < 0.05
    out["significant_holm_05"] = out["p_holm"] < 0.05

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    with args.details.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    print("\nSummary")
    print(
        out[
            [
                "trait",
                "n_items",
                "oof_mean_effect",
                "positive_oof_item_rate",
                "p_selection_aware",
                "p_bh",
                "significant_bh_05",
                "most_selected_layer",
                "most_selected_coef",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.6g}")
    )
    print(f"\nBH significant: {int(out['significant_bh_05'].sum())}/{len(out)}")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
