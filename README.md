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
python eval/compare.py --all --layer 20
python scripts/compare_extract.py
python scripts/analyze_r2_vs_cohensd.py
```

`eval/compare.py` reads the positive, intermediate, and negative evaluation
responses and regenerates the projection-score regression summaries. The
extraction-set script computes positive-negative separation and Cohen's d.

### Repeated-measures prompt analysis

```bash
python scripts/repeated_measures_prompt_anova.py
```

This averages the 10 generations in each question-prompt cell, treats the 20
questions as subjects, and tests the five positive prompt variants as a
within-subject factor. Greenhouse-Geisser correction is applied when the
sphericity test requires it, followed by Benjamini-Hochberg correction across
the 18 EMS.

### Cross-fitted YSQ-L3 effects

```bash
python scripts/crossfit_middle_layer_permutation.py
python scripts/plot_crossfit_ysq_effects.py
```

The first command performs leave-one-item-out parameter selection over Layers
15 and 20 and coefficients 0.5, 1.0, 1.5, 2.0, and 2.5. It reruns parameter
selection within every sign-flip configuration and applies Benjamini-Hochberg
and Holm corrections across EMS. The second command regenerates the associated
plot from those results.

### Layer and coefficient analyses

```bash
python scripts/plot_aggregate_layer_coef_trend.py
python scripts/plot_representative_coef_panel.py
python scripts/plot_all_ems_coef_trends.py
```

These commands regenerate the aggregate layer-by-coefficient heatmap, the
representative coefficient panel, and the all-EMS coefficient trends from the
fixed deterministic-decoding YSQ caches.

### Prompt robustness

```bash
python scripts/plot_centered_band.py
```

This reproduces the comparison of five intermediate EMS prompts with five
generic prompts under the fixed activation-vector condition at Layer 15 and
coefficient 2.0 using the archived caches.

### EMS vector structure

```bash
python scripts/ems_vector_structural_analysis.py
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
  --sensitivity-exclude-trial Enmeshment__q2
```

Rater identifiers in the public dataset are arbitrary and do not encode names
or initials.

## Rerun model experiments

The paper used `Qwen/Qwen2.5-7B-Instruct`. Scripts accept either that Hugging
Face model ID or a local model directory. For example, after extracting the
published vector archive:

```bash
tar -xzf data/vectors/persona_vector.tar.gz -C data/vectors
python scripts/run_temp0_steering_grid.py \
  --model Qwen/Qwen2.5-7B-Instruct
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

For LLM-judge calls, copy `.env.example` to `.env` and set an API key and an
OpenAI-compatible endpoint. The manuscript used DeepSeek-V3.2-Exp-chat as the
evaluator; pass the corresponding provider model identifier through the
`judge_model` argument when running `eval/eval_persona.py` or
`eval/judge_persona.py`.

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
as `--model`, `--vector-template`, and `--output-dir` arguments.

## Data provenance

The Zenodo archive is the fixed source for all reported analyses. It includes
the corrected Mistrust or Abuse and Emotional Inhibition YSQ results,
anonymized expert rankings, fixed prompts, generated responses, and extracted
activation vectors. Derived statistics and figures are intentionally generated
by this repository rather than duplicated in the data archive.

