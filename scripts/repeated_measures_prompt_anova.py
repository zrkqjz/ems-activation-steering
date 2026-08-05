import argparse
from pathlib import Path

import pandas as pd
import pingouin as pg
from scipy.stats import f
from statsmodels.stats.multitest import multipletests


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


def parse_question_id(question_id: str) -> tuple[int, int]:
    parts = question_id.rsplit("_", maxsplit=3)
    if len(parts) != 4:
        raise ValueError(f"Cannot parse question_id: {question_id}")
    return int(parts[1]), int(parts[3])


def load_cell_means(data_dir: Path, trait: str, group: str) -> pd.DataFrame:
    path = data_dir / f"{trait}_{group}_instruct.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, usecols=["question_id", trait]).dropna(subset=["question_id", trait])
    parsed = df["question_id"].apply(parse_question_id)
    df["subject"] = parsed.apply(lambda item: item[0])
    df["prompt_variant"] = parsed.apply(lambda item: item[1])

    cell_means = (
        df.groupby(["subject", "prompt_variant"], as_index=False)
        .agg(score=(trait, "mean"), n_raw=(trait, "size"))
        .sort_values(["subject", "prompt_variant"])
    )
    return cell_means


def old_oneway_eta_squared(cell_means: pd.DataFrame) -> float:
    grand_mean = cell_means["score"].mean()
    prompt_means = cell_means.groupby("prompt_variant")["score"].mean()
    n_per_prompt = cell_means.groupby("prompt_variant").size()
    ss_between = sum(n_per_prompt.loc[prompt] * (mean - grand_mean) ** 2 for prompt, mean in prompt_means.items())
    ss_total = ((cell_means["score"] - grand_mean) ** 2).sum()
    return ss_between / ss_total


def analyze_trait(data_dir: Path, trait: str, group: str) -> dict:
    cell_means = load_cell_means(data_dir, trait, group)
    n_subjects = cell_means["subject"].nunique()
    n_prompts = cell_means["prompt_variant"].nunique()

    expected_cells = n_subjects * n_prompts
    if len(cell_means) != expected_cells:
        raise ValueError(f"{trait}: incomplete design, found {len(cell_means)} cells, expected {expected_cells}")

    raw_counts = cell_means["n_raw"].unique()
    if len(raw_counts) != 1:
        raw_count_text = ";".join(str(int(x)) for x in sorted(raw_counts))
    else:
        raw_count_text = str(int(raw_counts[0]))

    anova_np2 = pg.rm_anova(
        data=cell_means,
        dv="score",
        within="prompt_variant",
        subject="subject",
        detailed=True,
        effsize="np2",
    )
    anova_ng2 = pg.rm_anova(
        data=cell_means,
        dv="score",
        within="prompt_variant",
        subject="subject",
        detailed=True,
        effsize="ng2",
    )

    effect_row_np2 = anova_np2.loc[anova_np2["Source"] == "prompt_variant"].iloc[0]
    effect_row_ng2 = anova_ng2.loc[anova_ng2["Source"] == "prompt_variant"].iloc[0]
    sphericity = pg.sphericity(
        data=cell_means,
        dv="score",
        within="prompt_variant",
        subject="subject",
    )
    eps = float(effect_row_np2["eps"])
    sphericity_p = float(sphericity.pval)
    use_gg = sphericity_p < 0.05

    df1 = float(effect_row_np2["DF"])
    error_df = float(anova_np2.loc[anova_np2["Source"] == "Error", "DF"].iloc[0])
    df1_report = df1 * eps if use_gg else df1
    df2_report = error_df * eps if use_gg else error_df
    f_value = float(effect_row_np2["F"])
    p_unc = float(effect_row_np2["p_unc"])
    p_gg = float(f.sf(f_value, df1 * eps, error_df * eps))
    p_used = p_gg if use_gg else p_unc

    return {
        "trait": trait,
        "group": group,
        "n_subjects_questions": int(n_subjects),
        "n_prompt_variants": int(n_prompts),
        "n_raw_per_cell": raw_count_text,
        "n_cell_means": int(len(cell_means)),
        "df1_uncorrected": df1,
        "df2_uncorrected": error_df,
        "greenhouse_geisser_epsilon": eps,
        "sphericity_w": float(sphericity.W),
        "sphericity_p": sphericity_p,
        "greenhouse_geisser_used": bool(use_gg),
        "df1_report": df1_report,
        "df2_report": df2_report,
        "F": f_value,
        "p_uncorrected": p_unc,
        "p_greenhouse_geisser": p_gg,
        "p_used_for_fdr": p_used,
        "partial_eta_squared": float(effect_row_np2["np2"]),
        "generalized_eta_squared": float(effect_row_ng2["ng2"]),
        "old_oneway_eta_squared": old_oneway_eta_squared(cell_means),
        "grand_mean": float(cell_means["score"].mean()),
        "grand_std": float(cell_means["score"].std(ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repeated-measures ANOVA for prompt-variant effects on EMS scores."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("eval_persona_eval/Qwen2.5-7B-Instruct"),
        help="Directory containing <trait>_<group>_instruct.csv files.",
    )
    parser.add_argument("--group", default="pos", choices=["pos", "mid", "neg"])
    parser.add_argument("--output", type=Path, default=Path("logs/prompt_brittleness_rm_anova.csv"))
    args = parser.parse_args()

    results = [analyze_trait(args.data_dir, trait, args.group) for trait in TRAITS]
    out = pd.DataFrame(results)
    _, p_fdr, _, _ = multipletests(out["p_used_for_fdr"], alpha=0.05, method="fdr_bh")
    out["p_fdr"] = p_fdr
    out["significant_fdr_05"] = out["p_fdr"] < 0.05

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    display_cols = [
        "trait",
        "df1_report",
        "df2_report",
        "F",
        "p_used_for_fdr",
        "p_fdr",
        "partial_eta_squared",
        "generalized_eta_squared",
        "greenhouse_geisser_used",
    ]
    print(out[display_cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nSaved results to {args.output}")
    print(f"FDR significant at .05: {int(out['significant_fdr_05'].sum())}/{len(out)}")


if __name__ == "__main__":
    main()
