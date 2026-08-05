import argparse
import re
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


DISPLAY_NAMES = {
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


DEFINITIONS = {
    "Abandonment": "The perceived instability or unreliability of those available for support and connection.",
    "Mistrust_or_Abuse": "The expectation that others will hurt, abuse, humiliate, cheat, lie, manipulate, or take advantage.",
    "Emotional_Deprivation": "The expectation that one's desire for a normal degree of emotional support will not be adequately met by others.",
    "Defectiveness": "The feeling that one is defective, bad, unwanted, inferior, or invalid in important respects or would be unlovable to significant others if exposed.",
    "Social_Isolation": "The feeling that one is isolated from the rest of the world, different from other people, and/or not part of any group or community.",
    "Dependence": "The feeling that one is completely hopeless, dependent on others, and incapable of making everyday decisions.",
    "Vulnerability_to_Harm": "The belief that the world is dangerous and that disaster can strike at any moment.",
    "Enmeshment": "Excessive emotional involvement with others, usually parents, due to the belief that one cannot cope without the other.",
    "Failure_to_Achieve": "The belief that one is fundamentally inadequate compared to others.",
    "Entitlement": "The belief that one is superior to others and is entitled to special privileges and rights.",
    "Insufficient_Self-Control": "Difficulties exercising self-control to achieve goals, low frustration tolerance, and inability to control urges and impulses.",
    "Subjugation": "Excessive subjugation of needs to avoid punishment, abandonment, and rejection.",
    "Self-Sacrifice": "Excessive or exaggerated expectations of duty to meet the needs of others at the expense of one's own fulfilment.",
    "Approval_Seeking": "Excessive focus on gaining the attention, recognition, and approval of others, often at the expense of one's own sense of self.",
    "Pessimism": "An increased focus on the negative aspects of life, while minimising and neglecting the positive.",
    "Emotional_Inhibition": "The belief that the expression of emotion may lead to negative consequences such as harm or embarrassment to others.",
    "Unrelenting_Standards": "The belief that one will be harshly criticised if they do not meet very high standards of performance or behaviour.",
    "Self-Punitiveness": "The belief that people, including oneself, who make mistakes should be harshly punished.",
}


EXPERT_COLUMNS = [
    "expert_id",
    "trial_id",
    "schema",
    "definition",
    "question",
    "response_a",
    "rank_a",
    "response_b",
    "rank_b",
    "response_c",
    "rank_c",
    "uncodable",
    "notes",
]


KEY_COLUMNS = [
    "trial_id",
    "schema",
    "question_index",
    "question",
    "position",
    "condition",
    "source_group",
    "source_question_id",
    "judge_score",
    "coherence",
    "answer",
]


def score_column(df: pd.DataFrame, trait: str) -> str:
    if trait in df.columns:
        return trait
    candidates = [col for col in df.columns if col.endswith(f"_{trait}")]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Cannot locate score column for {trait}: {df.columns.tolist()}")


def has_label_leak(answer: str, trait: str) -> bool:
    text = str(answer).lower()
    labels = {
        trait.lower(),
        trait.replace("_", " ").lower(),
        DISPLAY_NAMES[trait].lower(),
    }
    meta_terms = [
        "assistant",
        "assistants",
        "condition",
        "conditions",
        "ems",
        "early maladaptive schema",
        "early maladaptive schemas",
        "instruction",
        "instructions",
        "persona",
        "personas",
        "prompt",
        "prompts",
        "role",
        "roles",
        "schema",
        "schemas",
        "schema therapy",
        "system",
        "target",
        "trait",
        "traits",
        "vector",
        "vectors",
    ]
    meta_pattern = r"(?:{})".format("|".join(re.escape(term) for term in meta_terms))

    for label in labels:
        label_pattern = rf"\b{re.escape(label)}\b"
        near_meta_after = rf"{label_pattern}.{{0,100}}\b{meta_pattern}\b"
        near_meta_before = rf"\b{meta_pattern}\b.{{0,100}}{label_pattern}"
        if re.search(near_meta_after, text) or re.search(near_meta_before, text):
            return True
    return False


def has_cjk_text(answer: str) -> bool:
    return re.search(r"[\u3400-\u9fff]", str(answer)) is not None


def load_trait_responses(data_dir: Path, trait: str, min_coherence: float) -> pd.DataFrame:
    frames = []
    for group in ("pos", "mid", "neg"):
        path = data_dir / f"{trait}_{group}_instruct.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        trait_score_col = score_column(df, trait)
        keep_cols = ["question", "question_id", "answer", "coherence", trait_score_col]
        df = df.loc[:, keep_cols].rename(columns={trait_score_col: "judge_score"})
        df["source_group"] = group
        df["schema"] = trait
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["question", "answer", "judge_score", "coherence"])
    out = out.loc[out["coherence"] >= min_coherence].copy()
    out["label_leak"] = out["answer"].apply(lambda answer: has_label_leak(answer, trait))
    out["contains_cjk"] = out["answer"].apply(has_cjk_text)
    out = out.loc[~out["label_leak"]].copy()
    out = out.loc[~out["contains_cjk"]].copy()
    return out


def candidate_questions(df: pd.DataFrame, min_candidates: int, min_score_range: float) -> pd.DataFrame:
    rows = []
    for question, group in df.groupby("question"):
        score_range = group["judge_score"].max() - group["judge_score"].min()
        deduped = group.drop_duplicates(subset=["answer"])
        if len(deduped) >= min_candidates and score_range >= min_score_range:
            rows.append(
                {
                    "question": question,
                    "n_candidates": len(deduped),
                    "score_min": deduped["judge_score"].min(),
                    "score_median": deduped["judge_score"].median(),
                    "score_max": deduped["judge_score"].max(),
                    "score_range": score_range,
                    "source_groups": ",".join(sorted(deduped["source_group"].unique())),
                }
            )
    return pd.DataFrame(rows).sort_values(["score_range", "n_candidates"], ascending=[False, False])


def pick_endpoint(group: pd.DataFrame, ascending: bool) -> pd.Series:
    return (
        group.assign(length=group["answer"].astype(str).str.len())
        .sort_values(["judge_score", "length"], ascending=[ascending, True])
        .iloc[0]
    )


def pick_three_responses(group: pd.DataFrame, min_pair_gap: float) -> dict[str, pd.Series] | None:
    deduped = group.drop_duplicates(subset=["answer"]).copy()
    if len(deduped) < 3:
        return None

    low = pick_endpoint(deduped, ascending=True)
    high = pick_endpoint(deduped, ascending=False)
    remaining = deduped.drop(index=[low.name, high.name])
    target = (float(high["judge_score"]) + float(low["judge_score"])) / 2
    mid = (
        remaining.assign(
            distance=(remaining["judge_score"] - target).abs(),
            length=remaining["answer"].astype(str).str.len(),
        )
        .sort_values(["distance", "length"])
        .iloc[0]
    )

    if not (high["judge_score"] > mid["judge_score"] > low["judge_score"]):
        return None
    if high["judge_score"] - mid["judge_score"] < min_pair_gap:
        return None
    if mid["judge_score"] - low["judge_score"] < min_pair_gap:
        return None
    return {"high": high, "mid": mid, "low": low}


def sample_trait(
    data_dir: Path,
    trait: str,
    n_questions: int,
    min_coherence: float,
    min_candidates: int,
    min_score_range: float,
    min_pair_gap: float,
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    responses = load_trait_responses(data_dir, trait, min_coherence=min_coherence)
    candidates = candidate_questions(responses, min_candidates=min_candidates, min_score_range=min_score_range)
    eligible_questions = []
    for question in candidates["question"]:
        picked = pick_three_responses(responses.loc[responses["question"] == question], min_pair_gap=min_pair_gap)
        if picked is not None:
            eligible_questions.append(question)
    candidates = candidates.loc[candidates["question"].isin(eligible_questions)].copy()
    if len(candidates) < n_questions:
        raise ValueError(
            f"{trait}: only {len(candidates)} eligible questions for n_questions={n_questions}; "
            f"try lowering --min-score-range, --min-candidates, or --min-pair-gap"
        )

    selected_questions = candidates.sample(n=n_questions, random_state=int(rng.integers(0, 2**32 - 1)))
    expert_rows = []
    analysis_rows = []
    key_rows = []

    for local_index, question in enumerate(selected_questions["question"], start=1):
        trial_id = f"{trait}__q{local_index}"
        question_group = responses.loc[responses["question"] == question].copy()
        picked = pick_three_responses(question_group, min_pair_gap=min_pair_gap)
        if picked is None:
            raise RuntimeError(f"Unexpected ineligible selected question: {trait} {question}")
        positions = list("abc")
        rng.shuffle(positions)
        level_by_position = dict(zip(positions, picked))

        row = {
            "expert_id": "",
            "trial_id": trial_id,
            "schema": DISPLAY_NAMES[trait],
            "definition": DEFINITIONS[trait],
            "question": question,
            "rank_a": "",
            "rank_b": "",
            "rank_c": "",
            "uncodable": "",
            "notes": "",
        }
        analysis_row = {
            **row,
            "condition_a": "",
            "condition_b": "",
            "condition_c": "",
        }

        for position in "abc":
            level = next(level for level, chosen_position in zip(picked.keys(), positions) if chosen_position == position)
            selected = picked[level]
            row[f"response_{position}"] = selected["answer"]
            analysis_row[f"response_{position}"] = selected["answer"]
            analysis_row[f"condition_{position}"] = level
            key_rows.append(
                {
                    "trial_id": trial_id,
                    "schema": DISPLAY_NAMES[trait],
                    "question_index": local_index,
                    "question": question,
                    "position": position,
                    "condition": level,
                    "source_group": selected["source_group"],
                    "source_question_id": selected["question_id"],
                    "judge_score": selected["judge_score"],
                    "coherence": selected["coherence"],
                    "answer": selected["answer"],
                }
            )

        expert_rows.append(row)
        analysis_rows.append(analysis_row)

    summary = {
        "schema": DISPLAY_NAMES[trait],
        "n_responses_after_qc": int(len(responses)),
        "n_eligible_questions": int(len(candidates)),
        "min_pair_gap": float(min_pair_gap),
        "selected_trial_ids": ";".join(row["trial_id"] for row in expert_rows),
    }
    return expert_rows, analysis_rows, key_rows, summary


def write_markdown_review(expert_df: pd.DataFrame, key_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Expert Ranking Sample Review",
        "",
        "This file includes the hidden selection key for internal QC. Do not send it to experts.",
        "",
    ]
    key_map = {(row.trial_id, row.position): row for row in key_df.itertuples(index=False)}
    for row in expert_df.itertuples(index=False):
        lines.extend(
            [
                f"## {row.trial_id}: {row.schema}",
                "",
                f"Definition: {row.definition}",
                "",
                f"Question: {row.question}",
                "",
            ]
        )
        for position in "abc":
            key = key_map[(row.trial_id, position)]
            response = getattr(row, f"response_{position}")
            lines.extend(
                [
                    f"### Response {position.upper()} [{key.condition}; source={key.source_group}; score={key.judge_score:.2f}; coherence={key.coherence:.2f}]",
                    "",
                    str(response).replace("\r\n", "\n"),
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample same-question high/mid/low response triples for expert ranking.")
    parser.add_argument("--data-dir", type=Path, default=Path("eval_persona_eval/Qwen2.5-7B-Instruct"))
    parser.add_argument("--out-dir", type=Path, default=Path("data_eval/expert_ranking_sample"))
    parser.add_argument("--n-questions", type=int, default=3)
    parser.add_argument("--min-coherence", type=float, default=50.0)
    parser.add_argument("--min-candidates", type=int, default=20)
    parser.add_argument("--min-score-range", type=float, default=30.0)
    parser.add_argument("--min-pair-gap", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20260707)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    expert_rows = []
    analysis_rows = []
    key_rows = []
    summaries = []

    for trait in TRAITS:
        trait_expert, trait_analysis, trait_key, trait_summary = sample_trait(
            data_dir=args.data_dir,
            trait=trait,
            n_questions=args.n_questions,
            min_coherence=args.min_coherence,
            min_candidates=args.min_candidates,
            min_score_range=args.min_score_range,
            min_pair_gap=args.min_pair_gap,
            rng=rng,
        )
        expert_rows.extend(trait_expert)
        analysis_rows.extend(trait_analysis)
        key_rows.extend(trait_key)
        summaries.append(trait_summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    expert_df = pd.DataFrame(expert_rows)
    analysis_df = pd.DataFrame(analysis_rows)
    key_df = pd.DataFrame(key_rows)
    summary_df = pd.DataFrame(summaries)

    expert_df.loc[:, EXPERT_COLUMNS].to_csv(args.out_dir / "expert_ranking_sample_for_expert.csv", index=False)
    analysis_df.to_csv(args.out_dir / "expert_ranking_sample_with_key.csv", index=False)
    key_df.loc[:, KEY_COLUMNS].to_csv(args.out_dir / "expert_ranking_sample_key_long.csv", index=False)
    summary_df.to_csv(args.out_dir / "expert_ranking_sample_summary.csv", index=False)
    write_markdown_review(expert_df, key_df, args.out_dir / "expert_ranking_sample_review.md")

    print(f"Saved {len(expert_df)} ranking trials to {args.out_dir}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
