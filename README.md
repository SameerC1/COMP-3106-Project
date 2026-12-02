# Data Leakage Detection and Repair Using Genetic Algorithms

## Project Overview

This project investigates how data leakage in machine learning pipelines can be detected and automatically repaired using a Genetic Algorithm (GA). The approach is compared with random search, exhaustive search and rule-based repair.

The objective is to remove data leakage while preserving model performance and minimizing unnecessary repair operations.

## Leakage Types

The project investigates four types of data leakage:

- **Feature selection leakage:** Feature selection is performed using training and validation data.
- **Oversampling leakage:** Validation samples are introduced into the training process during oversampling.
- **Duplicate row leakage:** Validation samples are duplicated into the training dataset.
- **Scaling leakage:** The scaler is fitted using data outside the training partition.

## Datasets

- Wisconsin Diagnostic Breast Cancer (WDBC)
- Spambase

Each dataset is divided into approximately:

| Partition | Percentage |
|---|---:|
| Training | 45% |
| Internal validation | 15% |
| Holdout validation | 20% |
| Independent final test | 20% |

The final-test partition remains fixed across development split seeds and is excluded from model training and repair selection.

## Repair Chromosome

Each candidate repair is represented by four binary genes:

| Gene | Repair operation |
|---|---|
| `restrict_selector` | Restrict feature selection to training data |
| `restrict_oversampling` | Restrict oversampling to training data |
| `drop_duplicates` | Remove overlapping training samples |
| `restrict_scaler` | Restrict scaler fitting to training data |

The four binary genes produce 16 possible repair combinations.

## Repair Methods

The following methods are evaluated:

- Original pipeline without repair
- Rule-based repair
- Random search
- Exhaustive search
- Genetic Algorithm

A repair is accepted when all detected leakage is removed and the mean holdout balanced accuracy does not decrease by more than two percentage points.

Accepted candidates are ranked using absolute performance gap reduction and the number of enabled repair operations.

## Environment Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Install Matplotlib for generating figures if it is not already installed:

```bash
python -m pip install matplotlib
```

## Running the Tests

```bash
python -m pytest -v
```

## Reproducing the Experiments

### 1. Generate the dataset splits

```bash
python data_splits.py --seeds 42 43 44 45 46
```

### 2. Run the benchmark experiments

```bash
python run_experiments.py
```

The experimental configuration includes:

- Two datasets
- Eight leakage conditions per dataset
- Five development split seeds
- Five search seeds
- Candidate budgets of 4, 8, 12 and 16
- Twenty benchmark configurations

### 3. Analyze the benchmark results

```bash
python analyze_experiments.py
```

### 4. Evaluate leakage detection

```bash
python evaluate_detection.py
```

### 5. Evaluate independent final-test performance

```bash
python evaluate_final_test.py
```

### 6. Generate figures

```bash
python plot_results.py
```

Generated results are saved in:

```text
results/expanded_experiments/analysis/
```

Generated figures are saved in:

```text
results/expanded_experiments/analysis/figures/
```

## Project Structure

| File | Description |
|---|---|
| `dataset_loader.py` | Loads the WDBC and Spambase datasets |
| `data_splits.py` | Creates and validates dataset partitions |
| `pipelines.py` | Builds and fits machine learning pipelines |
| `leak_injector.py` | Introduces controlled leakage |
| `checker.py` | Detects leakage using pipeline provenance |
| `repair_rules.py` | Implements rule-based repair |
| `repair_search.py` | Implements GA, random and exhaustive search |
| `evaluation.py` | Evaluates and ranks repair candidates |
| `benchmark_runner.py` | Executes benchmark comparisons |
| `run_experiments.py` | Runs all experimental configurations |
| `analyze_experiments.py` | Aggregates experimental results |
| `evaluate_detection.py` | Calculates detection metrics |
| `evaluate_final_test.py` | Evaluates selected pipelines on independent test data |
| `plot_results.py` | Generates experimental figures |
| `test_chromosome_expansion.py` | Tests expanded chromosome functionality |

## Experimental Results

### Leakage Detection

The leakage checker achieved the following results across 320 controlled leakage checks:

| Metric | Result |
|---|---:|
| Precision | 100% |
| Recall | 100% |
| F1-score | 1.00 |
| True positives | 120 |
| True negatives | 200 |
| False positives | 0 |
| False negatives | 0 |

### Accepted Repair Success

| Candidate budget | GA | Random search | Exhaustive | Rule-based |
|---:|---:|---:|---:|---:|
| 4 | 62.86% | 71.43% | 92.86% | 92.86% |
| 8 | 81.43% | 87.14% | 92.86% | 92.86% |
| 12 | 90.00% | 90.00% | 92.86% | 92.86% |
| 16 | 92.86% | 92.86% | 92.86% | 92.86% |

At full search coverage, all leaky cases had structurally clean candidates. However, one WDBC combined-leakage condition failed the holdout performance acceptance criterion.

### Independent Final-Test Performance

| Method | Balanced accuracy at budget 16 |
|---|---:|
| Original pipeline | 90.88% |
| Genetic Algorithm | 90.92% |
| Random search | 90.92% |
| Exhaustive search | 90.92% |
| Rule-based repair | 90.92% |

The results indicate that leakage repair approximately preserves independent final-test performance.

## Conclusion

The proposed system successfully detects and repairs the four controlled leakage types. Increasing the candidate budget improves the repair success rates of GA and random search.

GA does not outperform random search in the current four-gene search space. Rule-based repair is the most computationally efficient method in these experiments.

The small search space and availability of explicit leakage flags limit the potential advantages of evolutionary search. Future work could investigate larger repair spaces, additional preprocessing operations and more complex machine learning pipelines.

## Limitations

- The experiments use two datasets and four controlled leakage types.
- The search space contains only 16 possible chromosomes.
- Detection relies on recorded pipeline provenance.
- Perfect detection on controlled scenarios does not guarantee perfect detection of arbitrary real-world leakage.
- Repeated search seeds and shared final-test partitions are not independent datasets.

## Authors

- Sameer Chowdhury
- Nandita Nandita

COMP 3106 — Final Project