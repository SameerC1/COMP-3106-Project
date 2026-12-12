# Data Leakage Detection and Repair Using Genetic Algorithms

COMP 3106 – Final Project

**Authors:** Sameer Chowdhury and Nandita Nandita

## Overview

Data leakage occurs when information that should not be available during training is used to build a machine learning model. This can lead to misleading validation scores that do not reflect how the model performs on unseen data.

In this project, we investigate whether a genetic algorithm can automatically repair data leakage in machine learning pipelines without significantly reducing model performance. We compare the genetic algorithm with random search, exhaustive search and a rule-based approach.

## Leakage Types

We implemented four types of leakage:

| Leakage type | Description |
| --- | --- |
| Feature selection | The feature selector is fitted using both training and internal validation data. |
| Oversampling | Internal validation samples are introduced during oversampling. |
| Duplicate rows | Copies of internal validation samples are added to the training set. |
| Scaling | The scaler is fitted using data outside the training set. |

The leakage checker uses recorded row IDs and pipeline information to identify which operations have introduced leakage.

## Datasets

We use two classification datasets:

- Wisconsin Diagnostic Breast Cancer (WDBC)
- Spambase

Both datasets are divided into four partitions.

| Partition | Approximate size |
| --- | ---: |
| Training | 45% |
| Internal validation | 15% |
| Holdout validation | 20% |
| Final test | 20% |

Identical feature rows are grouped during splitting to prevent duplicates from unintentionally appearing across partitions.

The final-test partition remains fixed across all development split seeds and is not used during training, repair selection or candidate evaluation.

Both datasets are already included in `data/`, so no download is needed. `download.py` fetches them again from Kaggle if required (this needs `kagglehub`).

## Implementation

### Machine Learning Pipeline

The pipeline uses the following components:

- `StandardScaler` for scaling experiments
- `SelectKBest` with `f_classif` for feature selection
- `RandomOverSampler` for class balancing
- `DecisionTreeClassifier` for classification

We use balanced accuracy to evaluate model performance because both datasets contain class imbalance.

### Chromosome Representation

Each repair candidate is represented by a binary chromosome containing four genes.

| Gene | Repair operation |
| --- | --- |
| `restrict_selector` | Restrict feature selection to training data. |
| `restrict_oversampling` | Restrict oversampling to training data. |
| `drop_duplicates` | Remove training rows that overlap with validation data. |
| `restrict_scaler` | Restrict scaler fitting to training data. |

A gene is enabled when its value is `True`.

For example, the chromosome:

```python
(True, False, True, False)
```

repairs feature selection leakage and removes duplicate rows without enabling the other two repair operations.

With four binary genes, there are 16 possible repair combinations.

### Repair Methods

We compare five approaches:

| Method | Description |
| --- | --- |
| Original | Evaluates the pipeline without applying repairs. |
| Rule-based | Enables repair operations based on detected leakage flags. |
| Random search | Evaluates randomly selected chromosomes within a candidate budget. |
| Exhaustive search | Evaluates all 16 possible chromosomes. |
| Genetic algorithm | Uses selection, crossover and mutation to explore repair candidates. |

### Repair Evaluation

We distinguish between structural success and accepted repair success.

A candidate is structurally successful when no leakage flags remain. It is accepted when it is structurally clean and its mean holdout balanced accuracy does not decrease by more than two percentage points compared with the original pipeline.

Accepted candidates are ranked by absolute performance gap reduction, followed by the number of enabled repair operations.

The performance gap is calculated using internal validation and holdout balanced accuracy.

If no qualifying repair is found, the original pipeline is retained.

## Getting Started

The code was developed and tested with Python 3.13.

### 1. Clone the repository

```bash
git clone https://github.com/SameerC1/COMP-3106-Project.git
cd COMP-3106-Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the tests

```bash
python -m pytest -v
```

Expected result: `32 passed, 21 subtests passed`.

`test_repair_search.py`, `test_chromosome_expansion.py` and `test_evaluation.py` cover the chromosome space, search budgets, duplicate-candidate prevention, the leakage checker and rule-based repair. `regression_suite.py` covers the acceptance rule, candidate ranking, edit counting, cross-split duplicate detection and scaler tracing.

## Running the Experiments

The experiments use the following configuration:

| Setting | Value |
| --- | --- |
| Datasets | WDBC and Spambase |
| Conditions | 8 per dataset |
| Development split seeds | 42, 43, 44, 45, 46 |
| Search seeds | 42, 43, 44, 45, 46 |
| Candidate budgets | 4, 8, 12, 16 |
| Chromosome size | 4 |
| Search space | 16 candidates |
| Maximum mean holdout accuracy loss | 2 percentage points |

The candidate budget applies to GA and random search. Exhaustive search evaluates the entire search space.

### Generate dataset splits

```bash
python data_splits.py --seeds 42 43 44 45 46
```

Existing valid splits are reused.

### Run a pilot experiment

```bash
python benchmark_runner.py --mode pilot --datasets wdbc spambase --with-search
```

### Run the full experiments

```bash
python run_experiments.py
```

This runs all 20 combinations of candidate budgets and search seeds.

### Analyze the results

```bash
python analyze_experiments.py
```

### Evaluate leakage detection

```bash
python evaluate_detection.py
```

### Evaluate final-test performance

```bash
python evaluate_final_test.py
```

This reconstructs the previously selected pipelines and evaluates them on the reserved final-test partition without performing another repair search.

### Generate figures

```bash
python plot_results.py
```

The analysis, evaluation and plotting scripts read `results/expanded_experiments/` by default. Pass `--experiment-dir <folder>` to use another experiment folder.

### Reproduce the GA sensitivity analysis

The report compares the default GA (population 2, mutation rate 0.5) with a variant using population 4 and mutation rate 0.25 (`configs/benchmark_ga_pop4.json`). Every other setting is unchanged.

```bash
python run_experiments.py --config configs/benchmark_ga_pop4.json --output-dir results/ga_population4_experiments
python analyze_experiments.py --experiment-dir results/ga_population4_experiments
python plot_ga_sensitivity.py
```

The analysis tables and figures for this run are included in `results/ga_population4_experiments/analysis/`. `plot_ga_sensitivity.py` needs the analysis of both the default run and this run, and saves `results/figures/ga_sensitivity.png`.

## Project Structure

```text
COMP-3106-Project/
├── configs/                  # Benchmark configs (benchmark_ga_pop4.json: GA sensitivity run)
├── data/                     # WDBC and Spambase CSV files
├── splits/                   # Saved partitions for each split seed
├── results/                  # Generated experiment outputs
├── download.py               # Re-downloads the datasets from Kaggle
├── dataset_loader.py
├── data_splits.py
├── pipelines.py
├── leak_injector.py
├── checker.py
├── repair_rules.py
├── repair_search.py
├── evaluation.py
├── benchmark_runner.py
├── run_experiments.py
├── analyze_experiments.py
├── evaluate_detection.py
├── evaluate_final_test.py
├── plot_results.py
├── plot_ga_sensitivity.py
├── test_repair_search.py
├── test_evaluation.py
├── test_chromosome_expansion.py
├── regression_suite.py       # Acceptance, ranking and trace regression tests
├── pytest.ini
├── Analysis.ipynb            # Initial dataset exploration (output in analysis_output.txt)
├── SPEC_CHROMOSOME_TRACE.md  # Chromosome and trace contract between modules
├── requirements.txt
└── README.md
```

The main implementation is divided into the following components.

| File | Purpose |
| --- | --- |
| `dataset_loader.py` | Loads datasets and assigns row IDs. |
| `data_splits.py` | Generates and validates dataset partitions. |
| `pipelines.py` | Builds clean, leaky and repaired pipelines. |
| `leak_injector.py` | Introduces controlled leakage. |
| `checker.py` | Detects leakage using pipeline traces. |
| `repair_rules.py` | Generates rule-based repairs. |
| `repair_search.py` | Implements GA, random and exhaustive search. |
| `evaluation.py` | Evaluates and ranks repair candidates. |
| `benchmark_runner.py` | Runs experiments and records results. |

## Results

### Leakage Detection

The checker was evaluated on 80 original pipeline cases, resulting in 320 individual leakage checks.

| Metric | Result |
| --- | ---: |
| True positives | 120 |
| True negatives | 200 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-score | 1.00 |

All four controlled leakage types were correctly identified in the experiments.

### Structural Repair Success

| Budget | GA | Random search | Exhaustive | Rule-based |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 67.14% | 74.29% | 100% | 100% |
| 8 | 88.57% | 94.29% | 100% | 100% |
| 12 | 97.14% | 97.14% | 100% | 100% |
| 16 | 100% | 100% | 100% | 100% |

Both GA and random search achieved higher structural success as the candidate budget increased.

### Accepted Repair Success

| Budget | GA | Random search | Exhaustive | Rule-based |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 62.86% | 71.43% | 92.86% | 92.86% |
| 8 | 81.43% | 87.14% | 92.86% | 92.86% |
| 12 | 90.00% | 90.00% | 92.86% | 92.86% |
| 16 | 92.86% | 92.86% | 92.86% | 92.86% |

One combined-leakage condition in WDBC was structurally repaired but was not accepted because the mean holdout balanced accuracy decreased by approximately 2.35 percentage points, exceeding the allowed threshold.

### Runtime

Mean runtime per leaky case, measured in seconds:

| Budget | GA | Random search | Exhaustive | Rule-based |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.1523 | 0.1546 | 0.6501 | 0.0449 |
| 8 | 0.3117 | 0.3131 | 0.6369 | 0.0447 |
| 12 | 0.4766 | 0.4742 | 0.6377 | 0.0456 |
| 16 | 0.6368 | 0.6370 | 0.6373 | 0.0444 |

Rule-based repair required the least computation. The runtime of GA and random search increased with the candidate budget.

### Independent Final-Test Performance

Results at full search coverage:

| Method | Mean holdout balanced accuracy | Mean final-test balanced accuracy |
| --- | ---: | ---: |
| Original | 90.29% | 90.88% |
| GA | 89.92% | 90.92% |
| Random search | 89.92% | 90.92% |
| Exhaustive | 89.92% | 90.92% |
| Rule-based | 89.92% | 90.92% |

These averages include the original pipeline when no qualifying repair was found.

Although the mean holdout accuracy decreased slightly after repair, independent final-test accuracy remained approximately unchanged.

## Generated Outputs

Experiment results are stored in:

```text
results/expanded_experiments/
```

The analysis scripts generate the following CSV files under `results/expanded_experiments/analysis/`:

| File | Contents |
| --- | --- |
| `combined_summary.csv` | Combined benchmark outcomes |
| `combined_candidates.csv` | Detailed candidate evaluations |
| `repair_success.csv` | Structural and accepted repair success |
| `performance_metrics.csv` | Accuracy, gap reduction and edit counts |
| `runtime_metrics.csv` | Runtime measurements |
| `seed_variation.csv` | Variation across search seeds |
| `detection_metrics.csv` | Detection precision, recall and F1-score |
| `final_test_results.csv` | Individual final-test evaluations |
| `final_test_summary.csv` | Aggregated final-test performance |

The generated figures are saved in:

```text
results/expanded_experiments/analysis/figures/
```

Generated results are excluded from Git and can be reproduced using the experiment scripts.

## Discussion

The experiments show that structural leakage can be removed while approximately preserving performance on unseen data.

GA did not outperform random search in our experiments. This is likely related to the small search space, which contains only 16 possible candidates. Rule-based repair was particularly effective because the checker provides explicit information about which operations contain leakage.

Removing leakage also did not consistently reduce the absolute gap between internal validation and holdout accuracy. This suggests that the performance gap alone is not sufficient to determine whether a pipeline contains leakage.

## Limitations and Future Work

Our experiments are limited to two datasets, four controlled leakage types and a single classifier. The checker also depends on the availability of pipeline provenance, so its detection results may not generalize to pipelines where this information is unavailable.

The repeated experiments share datasets and final-test partitions and should not be treated as independent datasets.

A larger chromosome containing more preprocessing choices, feature selection parameters and model configurations would provide a more challenging search space for evaluating the effectiveness of GA.