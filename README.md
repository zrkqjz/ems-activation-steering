# Mechanistic Control of Large Language Models as Simulated Participants

This repository contains the experiment and analysis code for the manuscript
"Mechanistic Control of Large Language Models as Simulated Participants via
Linear Representation." It covers extraction of Early Maladaptive Schema
(EMS) activation vectors, projection-based validation, YSQ-L3 activation
intervention experiments, prompt-robustness analyses, expert-ranking analyses,
and the data-driven structural analyses reported in the revised manuscript.

The fixed data and experimental materials are archived at Zenodo:
[https://doi.org/10.5281/zenodo.21715792](https://doi.org/10.5281/zenodo.21715792).

## Repository layout

```text
activation_steer.py       activation intervention hooks
generate_vec.py           response-average vector extraction
judge.py                  log-probability LLM judge
eval/                     response generation, projection, and YSQ evaluation
scripts/                  paper analyses and figure-generation scripts
data/                     Zenodo dataset (downloaded separately; ignored by Git)
outputs/                  generated statistics and figures (ignored by Git)
```

## Installation

Python 3.10 or later is recommended. To reproduce analyses from the archived
data without loading Qwen, install the lightweight analysis dependencies:

```bash
python -m pip install -r requirements-analysis.txt
```

To generate responses, extract vectors, or rerun activation interventions,
install the complete environment instead. The pinned environment includes
PyTorch 2.6, Transformers 4.52, and vLLM 0.8:

```bash
python -m pip install -r requirements.txt
```

GPU memory sufficient to load Qwen2.5-7B-Instruct is required for the
generation and intervention experiments. Analysis of the published data can
be performed on CPU.

## Obtain the fixed data

Run the downloader from the repository root:

```bash
python scripts/download_data.py
```

This downloads Zenodo record `21715792`, verifies the archive checksum, and
installs its single top-level directory as `data/`. An already downloaded ZIP
can be used without network access:

```bash
python scripts/download_data.py \
  --archive /path/to/Mechanistic_Control_LLM_Simulated_Participants_Data_v1.0.0.zip
```

The resulting layout is:

```text
data/
  experimental_materials/
  response_data/
  ysq_data/
  expert_evaluation/
  vectors/persona_vector.tar.gz
```

The scripts use this layout by default. Alternative response-data locations
can be supplied through command-line arguments or the environment variables
documented below.

## Reproduce the revised analyses

All commands below are run from the repository root and write derived files
to `outputs/`.

### Projection and extraction-set analyses

```bash
EMS_EVALUATION_DIR=data/response_data/evaluation \
EMS_PROJECTION_OUTPUT_DIR=outputs/projection_analysis \
python eval/compare.py --all --layer 20

EMS_EXTRACTION_DIR=data/response_data/extraction \
EMS_PROJECTION_OUTPUT_DIR=outputs/projection_analysis \
python scripts/compare_extract.py

python scripts/analyze_r2_vs_cohensd.py \
  --r2-csv outputs/projection_analysis/overall_regression_layer20.csv \
  --d-csv outputs/projection_analysis/pos_neg_comparison.csv \
  --output-dir outputs/projection_analysis
```

`eval/compare.py` reads the positive, intermediate, and negative evaluation
responses and regenerates the projection-score regression summaries. The
extraction-set script computes positive-negative separation and Cohen's d.

### Repeated-measures prompt analysis

```bash
python scripts/repeated_measures_prompt_anova.py \
  --data-dir data/response_data/evaluation \
  --group pos \
  --output outputs/prompt_brittleness_rm_anova.csv
```

This averages the 10 generations in each question-prompt cell, treats the 20
questions as subjects, and tests the five positive prompt variants as a
within-subject factor. Greenhouse-Geisser correction is applied when the
sphericity test requires it, followed by Benjamini-Hochberg correction across
the 18 EMS.

### Cross-fitted YSQ-L3 effects

```bash
python scripts/crossfit_middle_layer_permutation.py \
  --data-dir data/ysq_data/parameter_grid \
  --baseline-path data/ysq_data/baseline_results.json \
  --output outputs/crossfit_middle_layer_permutation.csv \
  --details outputs/crossfit_middle_layer_selection_counts.json \
  --layers 15 20 \
  --coefs 0.5 1.0 1.5 2.0 2.5 \
  --exact-max-n 20 \
  --n-mc 200000 \
  --batch-size 4096 \
  --seed 20260707

python scripts/plot_crossfit_ysq_effects.py \
  --data-dir data/ysq_data/parameter_grid \
  --baseline-path data/ysq_data/baseline_results.json \
  --stats-path outputs/crossfit_middle_layer_permutation.csv \
  --layers 15 20 \
  --coefs 0.5 1.0 1.5 2.0 2.5 \
  --n-bootstrap 10000 \
  --seed 20260708 \
  --output-pdf outputs/figures/crossfit_ysq_effects.pdf \
  --output-png outputs/figures/crossfit_ysq_effects.png \
  --output-csv outputs/figures/crossfit_ysq_effects.csv
```

The first command performs leave-one-item-out parameter selection over Layers
15 and 20 and coefficients 0.5, 1.0, 1.5, 2.0, and 2.5. It reruns parameter
selection within every sign-flip configuration and applies Benjamini-Hochberg
and Holm corrections across EMS. The second command regenerates the associated
plot from those results.

### Layer and coefficient analyses

```bash
python scripts/plot_aggregate_layer_coef_trend.py \
  --data-dir data/ysq_data/parameter_grid \
  --baseline-path data/ysq_data/baseline_results.json \
  --output-dir outputs/figures

python scripts/plot_representative_coef_panel.py \
  --data-dir data/ysq_data/parameter_grid \
  --layer 15 \
  --traits Defectiveness Entitlement Approval_Seeking Emotional_Inhibition \
           Failure_to_Achieve Self-Sacrifice \
  --output-pdf outputs/figures/representative_coef_layer15.pdf \
  --output-png outputs/figures/representative_coef_layer15.png

python scripts/plot_all_ems_coef_trends.py \
  --data-dir data/ysq_data/parameter_grid \
  --baseline-path data/ysq_data/baseline_results.json \
  --layer 15 \
  --output-pdf outputs/figures/all_18_layer15_coef_trends.pdf \
  --output-png outputs/figures/all_18_layer15_coef_trends.png
```

These commands regenerate the aggregate layer-by-coefficient heatmap, the
representative coefficient panel, and the all-EMS coefficient trends from the
fixed deterministic-decoding YSQ caches.

### Prompt robustness

```bash
python scripts/plot_centered_band.py \
  --data_dir data/ysq_data/prompt_robustness \
  --coef 2.0 \
  --layer 15 \
  --prompt_type mid \
  --output outputs/figures/centered_band_prompt_vs_vector.png \
  --sd_output outputs/figures/sd_dumbbell_prompt_vs_vector.png \
  --sd_slope_output outputs/figures/sd_slopegraph_prompt_vs_vector.png
```

This reproduces the comparison of five intermediate EMS prompts with five
generic prompts under the fixed activation-vector condition at Layer 15 and
coefficient 2.0 using the archived caches.

### EMS vector structure

```bash
python scripts/ems_vector_structural_analysis.py \
  --tar-path data/vectors/persona_vector.tar.gz \
  --layer 15 \
  --output-dir outputs/ems_vector_structure \
  --n-permutations 10000 \
  --random-seed 0
```

The script reads the response-average vectors directly from
`data/vectors/persona_vector.tar.gz` and regenerates the cosine-similarity,
hierarchical-clustering, PCA, MDS, and domain-label permutation analyses.

### Expert rankings

```bash
python scripts/analyze_expert_rankings.py \
  --input data/expert_evaluation/expert_rater_1.csv \
          data/expert_evaluation/expert_rater_2.csv \
  --condition-key data/expert_evaluation/condition_key.csv \
  --expert-ids rater1,rater2 \
  --condition-order high,mid,low \
  --n-perm 100000 \
  --n-bootstrap 10000 \
  --seed 20260707 \
  --out-dir outputs/expert_rankings \
  --sensitivity-exclude-trial Enmeshment__q2
```

Rater identifiers in the public dataset are arbitrary and do not encode names
or initials.

## Rerun model experiments

### Fixed model and generation settings

The experiment used the following model checkpoints and request settings.
These values are listed explicitly because API aliases and library defaults
can change over time.

| Component | Fixed setting |
| --- | --- |
| Target model | `Qwen/Qwen2.5-7B-Instruct` |
| Experimental-material generator | Claude 3.7 Sonnet; maximum 16,000 output tokens; extended-thinking budget 5,000 tokens |
| EMS evaluator | `DeepSeek-V3.2-Exp-chat` |
| Qwen interview responses | 10 responses per question-prompt cell; temperature `1.0`; top-p `1.0`; minimum 1 and maximum 1,000 new tokens; no fixed generation seed |
| Judge request | EMS and coherence scored from 0 to 100; temperature `0.7`; seed `0`; maximum 16 output tokens; top 20 log-probability alternatives; minimum accepted numeric probability mass `0.25` |
| Vector filtering | positive EMS score >= 50; negative EMS score < 50; both coherence scores >= 50 |
| Saved intervention vector | response-token activation mean, positive minus negative |
| Projection validation | response-token activation mean projected at Layer 20 |
| YSQ parameter grid | greedy decoding; one response per item; Layers `1 5 10 15 20 25 28`; coefficients `0.5 1.0 1.5 2.0 2.5`; all token positions; maximum 64 new tokens |

The Qwen interview responses were sampled stochastically and no generation
seed was fixed in the original run. The archived response CSVs are therefore
the fixed realization used in the paper; a fresh run should reproduce the
procedure and aggregate tendency, not byte-identical responses.

The evaluator checkpoint must be distinguished from its API-facing name. The
historical provider exposed DeepSeek-V3.2-Exp-chat under the mutable alias
`deepseek-chat`, but that alias may now resolve to a newer model. Configure an
OpenAI-compatible endpoint that serves the exact DeepSeek-V3.2-Exp-chat
checkpoint, and pass that provider's model ID explicitly through
`--judge_model`. Do not rely on the evaluator default in the scripts.

### API configuration

Copy `.env.example` to `.env`, then set the endpoint and key for the service
hosting the exact evaluator checkpoint:

```bash
cp .env.example .env
export DEEPSEEK_V32_EXP_MODEL_ID=provider-model-id-for-v3.2-exp
```

`BASE_URL` and `OPENAI_API_KEY` are read from `.env`; the shell variable above
is used only to make the selected provider model ID explicit in the commands.

### Generate and judge one extraction condition

The following example reproduces the positive extraction condition for one
EMS. The command explicitly fixes every exposed generation and evaluator
parameter; temperature `1.0` is selected by the code because
`--n_per_question` is greater than one, and top-p `1.0` is fixed in
`eval/eval_persona.py`.

```bash
python -m eval.eval_persona \
  --model Qwen/Qwen2.5-7B-Instruct \
  --trait Abandonment \
  --output_path outputs/responses/extraction/Abandonment_pos_instruct.csv \
  --coef 0 \
  --steering_type response \
  --max_tokens 1000 \
  --n_per_question 10 \
  --batch_process=True \
  --max_concurrent_judges 100 \
  --persona_instruction_type pos \
  --assistant_name Abandonment \
  --judge_model "$DEEPSEEK_V32_EXP_MODEL_ID" \
  --version extract \
  --overwrite=False
```

For the paired negative condition, use
`--persona_instruction_type neg --assistant_name helpful` and write to
`Abandonment_neg_instruct.csv`. Each condition contains 5 prompt variants x
20 questions x 10 generations. To generate the distinct evaluation set, use
`--version eval`; its positive, negative, and intermediate assistant names in
the historical run were `Abandonment`, `helpful`, and `somewhatAbandonment`,
respectively. The last spelling intentionally records the exact historical
prompt formatting. The archived CSV `prompt` columns provide the authoritative
rendered prompts for all EMS and conditions.

The judge implementation in `judge.py` fixes its temperature, seed, output
limit, log-probability count, and the minimum numeric probability mass
(`0.25`) used to accept a score. `--max_concurrent_judges 100` affects request
throughput only.

### Extract a response-average vector

After generating and judging both contrastive conditions:

```bash
python generate_vec.py \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --pos_path outputs/responses/extraction/Abandonment_pos_instruct.csv \
  --neg_path outputs/responses/extraction/Abandonment_neg_instruct.csv \
  --trait Abandonment \
  --save_dir outputs/vectors/Qwen2.5-7B-Instruct \
  --threshold 50
```

### Recompute response projections

For example, to append the Layer 20 response-average projection to an
evaluation CSV:

```bash
python -m eval.cal_projection \
  --file_path data/response_data/evaluation/Abandonment_pos_instruct.csv \
  --vector_path_list data/vectors/persona_vectors/Qwen2.5-7B-Instruct/Abandonment_response_avg_diff.pt \
  --layer_list 20 \
  --projection_type proj \
  --model_name Qwen/Qwen2.5-7B-Instruct
```

This command modifies the CSV in place. Work on a copy if the archived input
files must remain unchanged.

### Rerun the YSQ parameter grid

After extracting the published vector archive:

```bash
tar -xzf data/vectors/persona_vector.tar.gz -C data/vectors
python scripts/run_temp0_steering_grid.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --vector-template 'data/vectors/persona_vectors/Qwen2.5-7B-Instruct/{trait}_response_avg_diff.pt' \
  --output-dir outputs/parameter_grid \
  --layers 1 5 10 15 20 25 28 \
  --coefs 0.5 1.0 1.5 2.0 2.5
```

The grid runner preserves the paper settings: deterministic decoding, one
response per YSQ item, Layers 1, 5, 10, 15, 20, 25, and 28, coefficients 0.5
through 2.5, activation applied at all token positions, and a 64-token output
limit. Existing cells in its output directory are skipped so interrupted runs
can be resumed.

The YSQ-L3 is a copyrighted third-party instrument and its verbatim item text
is not redistributed on Zenodo or in this repository. Rerunning questionnaire
generation therefore requires a legally obtained JSON copy with the structure
used by `eval/scale.py`. Point the code to it with:

```bash
export YSQ_L3_PATH=/path/to/YSQ-L3.json
```

Analysis of the published YSQ score arrays does not require the questionnaire
text.

## Path configuration

- `EMS_DATA_DIR`: root containing `experimental_materials/`; defaults to
  `data/`.
- `YSQ_L3_PATH`: private questionnaire JSON used only when rerunning YSQ
  generation; defaults to `data/YSQ-L3.json`.
- `EMS_EVALUATION_DIR`: projection-analysis CSV directory; defaults to
  `data/response_data/evaluation`.
- `EMS_EXTRACTION_DIR`: extraction-analysis CSV directory; defaults to
  `data/response_data/extraction`.
- `EMS_PROJECTION_OUTPUT_DIR`: projection-analysis output directory; defaults
  to `outputs/projection_analysis`.

Model and vector paths for the deterministic parameter grid are also exposed
as `--model`, `--vector-template`, and `--output-dir` arguments. Its tested
conditions are exposed as `--layers` and `--coefs`.

## Data provenance

The Zenodo archive is the fixed source for all reported analyses. It includes
the corrected Mistrust or Abuse and Emotional Inhibition YSQ results,
anonymized expert rankings, fixed prompts, generated responses, and extracted
activation vectors. Derived statistics and figures are intentionally generated
by this repository rather than duplicated in the data archive.

## Upstream code and license

Parts of the response-generation, activation-vector extraction, activation
steering, projection, and LLM-judge pipeline are adapted from the
[Persona Vectors](https://github.com/safety-research/persona_vectors)
repository. This repository adds the EMS-specific experimental pipeline,
YSQ-L3 evaluation workflow, revised statistical analyses, expert-ranking
analysis, data-release integration, and associated reproducibility tooling.

The code is distributed under the Apache License 2.0. See [LICENSE](LICENSE).
