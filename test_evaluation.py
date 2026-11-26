"""Regression tests for paired repair decisions and pilot reports."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd

from benchmark_runner import run_comparison
from evaluation import CaseEvaluator
from repair_search import ga


def evaluate_repair(gap_pairs, *, leaky_seeds=(), holdout_change_pp=0.0, **options):
    #Score a controlled selector repair using real source checks on each split
    partitions={seed: {"train": (pd.DataFrame(index=[seed]), None)} for seed in gap_pairs}

    def score(split, condition, *, restrict_selector, restrict_oversampling):
        train_ids=split["train"][0].index
        seed=train_ids[0]
        original_gap, repaired_gap=gap_pairs[seed]
        leaky=not restrict_selector or seed in leaky_seeds
        fitted=SimpleNamespace(
            selector_fit_ids=train_ids.append(pd.Index([-1])) if leaky else train_ids,
            classifier_source_ids=train_ids,
        )
        return {
            "gap_pp": repaired_gap if restrict_selector else original_gap,
            "holdout_balanced_accuracy": 0.8+(holdout_change_pp / 100 if restrict_selector else 0),
            "edit_count": int(restrict_selector),
        }, fitted

    evaluator=CaseEvaluator(score, condition="example", partitions_by_seed=partitions, **options)
    return evaluator.evaluate((True, False))


class EvaluationTests(unittest.TestCase):
    def test_clean_candidate_with_unchanged_gap_is_rejected(self):
        result=evaluate_repair({42: (-2, -2)})
        self.assertTrue(result["structurally_clean"])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["rejection_reasons"], ("no_gap_improvement",))

    def test_every_split_must_be_clean(self):
        result=evaluate_repair({42: (3, 1), 43: (4, 1)}, leaky_seeds=[43])
        self.assertTrue(result["per_seed"][42]["structurally_clean"])
        self.assertFalse(result["per_seed"][43]["structurally_clean"])
        self.assertFalse(result["structurally_clean"])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["rejection_reasons"], ("leak_remains",))

    def test_absolute_mode_compares_magnitudes_before_averaging(self):
        gaps={42: (-4, 1), 43: (4, 1)}
        signed=evaluate_repair(gaps)
        absolute=evaluate_repair(gaps, gap_mode="absolute")
        self.assertEqual(signed["mean_gap_reduction_pp"], -1)
        self.assertFalse(signed["accepted"])
        self.assertEqual(absolute["mean_gap_reduction_pp"], 3)
        self.assertTrue(absolute["accepted"])
        self.assertEqual(absolute["per_seed"][42]["original_metrics"]["gap_pp"], -4)

    def test_improvement_threshold_and_original_rounding_guard(self):
        for mode in ("signed", "absolute"):
            for reduction, accepted in [(0.009, False), (0.01, False), (0.011, True)]:
                with self.subTest(mode=mode, reduction=reduction):
                    result=evaluate_repair({42: (1+reduction, 1)}, gap_mode=mode,
                                             gap_improvement_tolerance_pp=0.01)
                    self.assertEqual(result["accepted"], accepted)
        self.assertTrue(evaluate_repair({42: (1.005, 1)})["accepted"])
        self.assertFalse(evaluate_repair({42: (1+1e-10, 1)})["accepted"])

    def test_two_point_holdout_limit_in_both_modes(self):
        for mode in ("signed", "absolute"):
            with self.subTest(mode=mode):
                at_limit=evaluate_repair({42: (3, 1)}, holdout_change_pp=-2, gap_mode=mode)
                below=evaluate_repair({42: (3, 1)}, holdout_change_pp=-2.01, gap_mode=mode)
                self.assertTrue(at_limit["accepted"])
                self.assertTrue(below["structurally_clean"])
                self.assertFalse(below["accepted"])
                self.assertEqual(below["rejection_reasons"], ("holdout_loss_exceeds_limit",))

    def test_invalid_settings(self):
        with self.assertRaisesRegex(ValueError, "gap_mode"):
            evaluate_repair({42: (1, 0)}, gap_mode="unknown")
        for value in (-0.01, float("nan"), float("inf"), "0.01", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate_repair({42: (1, 0)}, gap_improvement_tolerance_pp=value)


class PilotReportTests(unittest.TestCase):
    def test_reporting_preserves_pilot_and_counts_clean_rejected_proposals(self):
        with TemporaryDirectory() as tmp:
            options=dict(mode="pilot", datasets=["wdbc"], search_methods={"ga": ga})
            old_path=run_comparison(config={}, output_dir=Path(tmp) / "legacy", **options)
            new_path=run_comparison(config={"report_repair_outcomes": True},
                                      output_dir=Path(tmp) / "reported", **options)
            self.assertEqual(list(old_path.parent.iterdir()), [old_path])
            legacy=pd.read_csv(old_path)
            rows=pd.read_csv(new_path)
            summaries=pd.read_csv(new_path.with_name(new_path.stem+"_summary.csv"))

        self.assertNotIn("structurally_clean", legacy)
        self.assertNotIn("accepted", legacy)
        stable=legacy.columns.drop(["candidate_runtime_s", "method_runtime_s"])
        pd.testing.assert_frame_equal(rows[stable], legacy[stable], check_exact=True)
        self.assertTrue(rows["accepted"].eq(rows["candidate_status"].eq("accepted")).all())
        self.assertTrue(rows["structurally_clean"].eq(rows["trace_clean_all_seeds"]).all())
        ga_summary=summaries[summaries["method"].eq("ga")].set_index("condition")
        self.assertTrue(ga_summary.loc["clean", "structurally_clean"])
        self.assertFalse(ga_summary.loc["clean", "accepted"])
        rejected=ga_summary.loc["feature_selection_leak"]
        self.assertTrue(rejected["structurally_clean"])
        self.assertFalse(rejected["accepted"])
        self.assertFalse(rejected["selected_structurally_clean"])
        self.assertEqual(rejected["selection_status"], "no_qualifying_repair")

    def test_runner_applies_configured_gap_mode_and_threshold(self):
        config={"report_repair_outcomes": True, "gap_mode": "absolute",
                  "gap_improvement_tolerance_pp": 0.01}
        with TemporaryDirectory() as tmp:
            path=run_comparison(mode="pilot", datasets=["spambase"], config=config, output_dir=tmp)
            rows=pd.read_csv(path)
            summaries=pd.read_csv(path.with_name(path.stem+"_summary.csv"))
        repair=rows[rows["condition"].eq("combined_leak") & rows["method"].eq("rule_based")
                      & rows["proposed"]].iloc[0]
        self.assertAlmostEqual(repair["gap_reduction_pp"], abs(repair["original_gap_pp"])-abs(repair["gap_pp"]))
        self.assertTrue(repair["accepted"])
        self.assertTrue(summaries["gap_mode"].eq("absolute").all())
        self.assertTrue(summaries["gap_improvement_tolerance_pp"].eq(0.01).all())


if __name__=="__main__":
    unittest.main()
