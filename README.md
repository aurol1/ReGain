# ReGain

**Reference-Guided Recombination and Net Gain** optimizes language model programs by combining instruction edits across stages. ReGain uses cached validation results to estimate which edits will correct different errors, so it can rank new combinations before calling the language model.

[Algorithm](core/regain.py) · [Search loop](core/search.py) · [Run an experiment](#run-an-experiment) · [Methods](#methods) · [Outputs](#outputs)

## Method

**Reference-guided recombination.** Two programs can each improve on the same reference by changing different instructions. ReGain combines those edits even when one program descends from the other. In the HotpotQA experiments, the search first tries a lineage-based merge. If that attempt yields no candidate, ReGain looks for pairs that share a reference.

**Cache-guided greedy net coverage.** For each new reference-based combination, ReGain estimates how many errors an edit would correct and how many correct answers it would lose. It ranks candidates by the difference divided by the number of questions. The top candidate advances to screening if its estimated net coverage is nonnegative.

Screening compares an offspring with both parents on 64 validation questions. If its mean answer F1 matches or exceeds the better parent's score on those questions, the search evaluates the remaining 192 questions and reuses the 64 cached scores.

## Code guide

| File | Role |
| --- | --- |
| [core/regain.py](core/regain.py) | Generate reference-based candidates, estimate net coverage and rank offspring. |
| [core/search.py](core/search.py) | Revise instructions, maintain the validation cache and screen offspring. |
| [baselines/gepa.py](baselines/gepa.py) | Implement parent selection, reflection and lineage-based merging adapted from GEPA. |
| [baselines/skillopt_search.py](baselines/skillopt_search.py) | Connect the external SkillOpt trainer to the same HotpotQA task and scoring functions. |
| [experiments/hotpot.py](experiments/hotpot.py) | Select paragraphs and evidence, generate answers, cache stage outputs and score predictions. |
| [experiments/common.py](experiments/common.py) | Load models, count tokens, enforce the evaluation budget and select the final program. |
| [prepare.py](prepare.py) | Build the training, validation and test splits. |
| [run.py](run.py) | Run one method on one task model and save the results. |

## Setup

Use Python 3.10 or later, a CUDA-enabled installation of PyTorch, Hugging Face Transformers and Accelerate.

| Model flag | Hugging Face model | Role |
| --- | --- | --- |
| `qwen` | `Qwen/Qwen2.5-3B-Instruct` | Task execution and instruction revision |
| `llama` | `meta-llama/Llama-3.1-8B-Instruct` | Task execution with Qwen handling instruction revision |

## Prepare HotpotQA

Run the commands from the repository root. Place the two HotpotQA files under `data/`.

```text
data/
├── hotpot_train_v1.1.json
└── hotpot_dev_distractor_v1.json
```

Set `DATA_SEED` to an integer in your shell to control data sampling. Reuse the same `dataset.json` across methods and search seeds.

```bash
python prepare.py --data-dir data --data-seed "$DATA_SEED" --output dataset.json
```

The script alternates between bridge and comparison questions to sample 2,048 training and 256 validation questions without replacement. Eligible questions from the distractor development split form the test set.

To exclude questions used during development, pass `--exclude path/to/ids.json` with a JSON array of question IDs. The original exclusion list and data sampling seed are not included.

## Run an experiment

By default, each search runs the two seeds for the selected model in the order reported in the main HotpotQA table.

```bash
python run.py --data dataset.json --method regain --model llama --output runs/regain
python run.py --data dataset.json --method regain --model qwen --output runs/regain
```

Each run saves its results in a separate subdirectory under `--output`. The initial program runs once without search.

```bash
python run.py --data dataset.json --method initial --model llama --output runs/initial-llama
```

The default `--budget` allows 16,384 question-level evaluations per seed. Each search measures its own token use and selects the program with the highest mean validation F1 for testing.

## Methods

| `--method` | Experiment |
| --- | --- |
| `initial` | Evaluate the initial program without optimization. |
| `gepa` | GEPA (No Merge) revises one instruction at a time. |
| `gepa-merge` | GEPA-Merge adds lineage-based recombination. |
| `skillopt` | SkillOpt updates guidance for the three question-answering stages. |
| `regain` | ReGain adds reference-guided recombination and cache-guided ranking. |
| `regain-no-reference` | Disable reference-guided recombination and retain lineage-based proposals. |
| `regain-no-coverage` | Disable the net coverage criterion and rank reference-based proposals primarily by estimated F1 gain. |

## Outputs

| File | Contents |
| --- | --- |
| `results.json` | Selected instructions, test F1 and exact match (EM). Search runs also report the seed, validation F1, evaluation count and search token usage. |
| `predictions.json` | Per-question answers, selected paragraphs and evidence, and evaluation scores. |
| `programs.json` | Programs evaluated on the full validation set, their validation scores and cumulative evaluation counts. Search runs only. |

`search_tokens` counts input and output tokens for task execution and instruction revision during search. It excludes the final test pass. F1 and EM are stored on a 0–1 scale.
