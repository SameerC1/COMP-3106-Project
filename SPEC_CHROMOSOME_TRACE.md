# Four-gene repair and trace contract

## Chromosome

Each gene takes `False` or `True` (also `0` or `1`). An enabled gene requests the repair for that step. The four-gene space contains 16 candidates. `pipelines.REPAIR_GENES` gives the keyword order.

| Index | Keyword | Checker flag | Enabled action |
| --- | --- | --- | --- |
| 0 | `restrict_selector` | `selector` | Fit feature selection on the effective training rows. |
| 1 | `restrict_oversampling` | `oversampling` | Draw oversampling copies from effective training sources only. |
| 2 | `drop_duplicates` | `duplicates` | Drop training rows whose raw feature group also occurs in internal or holdout validation. |
| 3 | `restrict_scaler` | `scaler` | Fit an active scaler on the effective training rows. An absent scaler stays absent. |

`(False, False, False, False)` is the original. All four enabled fixes count as four edits, including fixes targeting a clean or absent step. Future tuning genes belong after index 3. This version accepts exactly four genes in extended mode and two in core mode.

## Pipeline and evaluator

```python
fit_pipeline(X_train, y_train, X_internal, y_internal, *, X_holdout=None,
             feature_selection_leak=False, oversampling_leak=False,
             duplicate_leak=False, scaler_leak=False, drop_duplicates=False,
             restrict_scaler=False, edits=None, random_state=42)

evaluate_case(partitions, condition, *, restrict_selector=False,
              restrict_oversampling=False, drop_duplicates=False,
              restrict_scaler=False)

CaseEvaluator(score_case, *, condition, partitions_by_seed,
              gap_mode="structural_holdout", gap_improvement_tolerance_pp=0.0,
              gene_count=2)
```

`pipelines.fit_pipeline` returns a `FittedPipeline`. Pass a four-item `edits` tuple for chromosome control, or use the Task 3 individual flags. Supply all three development feature frames for the duplicate and scaler experiments. Their columns must match and their original row IDs must be unique across partitions. Predict with `fit.predict(raw_features)` so the fitted scaler, when present, also transforms evaluation rows.

`benchmark_runner.evaluate_case` returns `(metrics, fit)`. Its `partitions` maps each of `train`, `internal_val` and `holdout_val` to an aligned features/labels pair. The runner constructs injection conditions. Search methods see candidate evaluations through the callback below.

```python
from benchmark_runner import evaluate_case, load_partitions
from evaluation import CaseEvaluator

parts = load_partitions("wdbc")
ev = CaseEvaluator(evaluate_case, condition="all_leaks",
                   partitions_by_seed={42: parts}, gene_count=4)
original = ev.original_flags(42)
result = ev.evaluate((False, False, True, True))
remaining = result["per_seed"][42]["flags"]
```

Here `original` contains all four flags. The candidate fixes duplicates and scaling, leaving `selector` and `oversampling`. Each split also exposes `candidate_fit`. The aggregate `structurally_clean` is true only when all splits have empty flag sets.

## Row traces

| `FittedPipeline` field | Type | Meaning |
| --- | --- | --- |
| `train_ids` | `pd.Index` | Effective training rows after duplicate injection and removal, before oversampling. |
| `selector_fit_ids` | `pd.Index` | Row IDs used to fit the feature selector. |
| `classifier_source_ids` | `pd.Index` | Source row ID for each classifier training position. Oversampled sources can repeat. |
| `scaler` / `scaler_fit_ids` | `StandardScaler` / `pd.Index`, or both `None` | Fitted scaler and actual fit rows. The leaky fit uses each original development row once. The repaired fit uses each effective training row once. |
| `duplicate_overlap_ids` | `pd.Index` | IDs on **both sides** of every training/validation feature-group overlap after the requested repair. An empty index means no overlap. |
| `copy_sources` | `pd.Series` | Synthetic training-copy ID → original internal-validation donor ID, including copies later dropped. Presence here records injection history. |

Duplicate groups use equality across every raw feature column before preprocessing. Labels and row IDs are excluded from the grouping key. Each copied row gets a fresh training ID, so the donor and its copy can be traced separately. Within-partition duplicates alone do not qualify. The scaler sees training, internal-validation and holdout **features** in the leaky experiment. The reserved final-test fold is excluded.

**Checker interface.** Call `checker.detect_leaks(fit, fit.train_ids)` for the partner checker. Its return type is a set of the flag names above. The current checker implements the first two stages. In four-gene mode the evaluator also reads the two new trace fields and unions the flags. `ev.original_flags(seed)` and `result["per_seed"][seed]["flags"]` expose that complete set. A nonempty overlap raises `duplicates`. An active scaler must have a complete, one-to-one trace of effective training IDs to pass. A missing active-scaler trace or a mismatch raises `scaler`.

## Search interface

```python
search(score, *, seed, budget, gap_tolerance_pp, **options)
score(edits)
```

`score(edits)` receives one candidate in gene order. It returns `edits`, `accepted`, `status`, `trace_clean`, `structurally_clean`, `edit_count`, `mean_gap_reduction_pp` and `mean_holdout_change_pp`. In the agreed mode, rank accepted candidates by mean paired reduction in absolute gap, then by enabled fix count. A zero or negative reduction can qualify. Acceptance requires clean traces and mean holdout loss at most 2 percentage points.

The runner caches distinct proposals per method. A proposed zero vector counts once. GA and random search receive the configured budget. Exhaustive search must call `score` for all 16 combinations in extended mode (four in core mode). Return the best accepted result or `None` using the existing search convention. The runner records proposals through `score` and applies the existing selection helper for its CSVs. The partner module supplied in this checkpoint still generates two-gene candidates. Its four-gene implementation can plug into the same `SEARCH_METHODS` registry or be passed to `run_comparison(..., search_methods=...)`.

## Conditions and commands

The four core conditions run in both modes. `extra_conditions` in `configs/benchmark.json` adds any subset of the following and enables four-gene evaluation.

| Condition | Injected stages |
| --- | --- |
| `duplicate_row_leak` | Duplicate rows |
| `scaler_leak` | Pre-split scaler |
| `duplicates_scaler_leak` | Duplicate rows and pre-split scaler |
| `all_leaks` | All four stages |

Run the extended seed-42 pilot with the original and deterministic repair methods.

```sh
python benchmark_runner.py --mode pilot --datasets wdbc spambase
```

For individual fit-source rows, use `python benchmark_runner.py --mode baseline`. The extended trace CSV records `stage=scaler` for scaler fit rows and `stage=duplicates` for remaining overlaps. A synthetic row has `source_partition=train` and a separate `donor_row_id`. Candidate CSVs also contain the two new repair genes, original leak flags, remaining candidate flags and trace counts.

For the core Task 2 pilot, set `extra_conditions` to `[]` and keep `gap_mode="structural_holdout"`. To reproduce the original week-2 CSV, also set `gap_mode="signed"`, `report_repair_outcomes=false`, both tolerances to zero, search seed to 42 and budget to four. Run either core pilot with the bundled search methods.

```sh
python benchmark_runner.py --mode pilot --datasets wdbc spambase --with-search
```
