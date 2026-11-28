import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark_runner as runner
from evaluation import CaseEvaluator, select_best_candidate
from leak_injector import copy_validation_rows
from pipelines import MODEL_SEED
from repair_search import exhaustive


def make_part(start, vals, labels):
    ids=pd.RangeIndex(start, start+len(vals), name="row_id")
    cols=[f"x{i}" for i in range(10)]
    feats=pd.DataFrame(np.add.outer(vals, np.arange(len(cols))), index=ids, columns=cols)
    return feats, pd.Series(labels, index=ids, name="label")


def make_parts():
    #validation positives sit between training classes
    return {
        "train": make_part(10, [-9, -8, -7, -5, -4, -3, -2, -1, 2, 3, 4, 6], [0]*8+[1]*4),
        "internal_val": make_part(30, [-10, -6, -2.5, -0.2, 0, 0.25], [0, 0, 0, 1, 1, 1]),
        "holdout_val": make_part(50, [-11, -6.5, -1.5, 1.5, 5, 8], [0, 0, 0, 1, 1, 1]),
        "final_test": make_part(70, [999, 1000], [0, 1]),
    }


@contextmanager
def use_splits(parts, root):
    x=pd.concat([x for x, _ in parts.values()])
    y=pd.concat([y for _, y in parts.values()])
    ids=x.index.to_series()
    split=pd.DataFrame({
        "row_id": ids.to_numpy(),
        "group_id": np.arange(len(ids)),
        "partition": [name for name, (x, _) in parts.items() for _ in x.index],
    })
    split.to_csv(root/"wdbc.csv", index=False)
    with patch.dict(runner.DATASETS, {"wdbc": lambda: (x, y, ids)}), patch.object(
        runner, "SPLITS_DIR", root
    ):
        yield


def make_eval(scores):
    ids=pd.Index([10, 11])
    split={"train": (pd.DataFrame(index=ids), None)}

    def score(parts, condition, *, restrict_selector, restrict_oversampling):
        bits=(restrict_selector, restrict_oversampling)
        gap, holdout, clean=scores.get(bits, (-8, 0.8, False))
        fit=SimpleNamespace(
            selector_fit_ids=ids if clean else ids.append(pd.Index([30])),
            classifier_source_ids=ids,
        )
        return {"gap_pp": gap, "holdout_balanced_accuracy": holdout}, fit

    return CaseEvaluator(score, condition="example", partitions_by_seed={42: split})


class AcceptanceTests(unittest.TestCase):
    def test_accept_within_limit(self):
        bits=(True, False)
        for holdout in (0.79, 0.78):
            with self.subTest(holdout=holdout):
                res=make_eval({bits: (-10, holdout, True)}).evaluate(bits)
                self.assertTrue(res["structurally_clean"])
                self.assertEqual(res["mean_gap_reduction_pp"], -2)
                self.assertTrue(res["accepted"])
                self.assertEqual(res["rejection_reasons"], ())

    def test_reject_holdout_loss(self):
        bits=(True, False)
        res=make_eval({bits: (2, 0.7799, True)}).evaluate(bits)
        self.assertTrue(res["structurally_clean"])
        self.assertAlmostEqual(res["mean_holdout_change_pp"], -2.01)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["rejection_reasons"], ("holdout_loss_exceeds_limit",))

    def test_reject_leaky_repair(self):
        bits=(True, False)
        res=make_eval({bits: (0, 0.86, False)}).evaluate(bits)
        self.assertGreater(res["mean_holdout_change_pp"], 0)
        self.assertGreater(res["mean_gap_reduction_pp"], 0)
        self.assertFalse(res["structurally_clean"])
        self.assertFalse(res["accepted"])
        self.assertEqual(res["rejection_reasons"], ("leak_remains",))

    def test_rank_gap_then_edits(self):
        few, low, many=(True, False), (False, True), (True, True)
        ev=make_eval({
            few: (-2, 0.8, True), low: (-6, 0.8, True), many: (2, 0.8, True),
        })
        a, b, c=(ev.evaluate(bits) for bits in (few, low, many))
        self.assertTrue(all(res["accepted"] for res in (a, b, c)))
        self.assertEqual([res["mean_gap_reduction_pp"] for res in (a, b, c)], [6, 2, 6])
        self.assertIs(select_best_candidate([b, c]), c)
        self.assertIs(select_best_candidate([c, a]), a)


class TraceTests(unittest.TestCase):
    def test_count_all_enabled_edits(self):
        ev=CaseEvaluator(runner.evaluate_case, condition="scaler_leak",
                           partitions_by_seed={42: make_parts()}, gene_count=4)
        res=ev.evaluate((True, False, True, True))
        self.assertTrue(res["accepted"])
        self.assertEqual(res["edit_count"], 3)
        self.assertEqual(res["per_seed"][42]["candidate_metrics"]["edit_count"], 3)

    def test_cross_split_duplicates(self):
        parts=make_parts()
        train, y=parts["train"]
        val, vy=parts["internal_val"]
        hold, hy=parts["holdout_val"]
        tr_id, hi_id=train.index[0], hold.index[0]
        #add a holdout match with a different id and label
        hold.loc[hi_id]=train.loc[tr_id]
        hy.loc[hi_id]=1-y.loc[tr_id]
        #keep a duplicate group within training
        train.iloc[2]=train.iloc[1]
        used=train.index.append([val.index, hold.index])

        x, fit_y, donors=copy_validation_rows(train, y, val, vy, used, seed=MODEL_SEED)
        self.assertEqual(len(donors), 1)
        cp, donor=next(iter(donors.items()))
        self.assertNotIn(cp, used)
        self.assertIn(donor, val.index)
        pd.testing.assert_series_equal(x.loc[cp], val.loc[donor], check_names=False)
        self.assertEqual(fit_y.loc[cp], vy.loc[donor])

        _, fit=runner.evaluate_case(parts, "duplicate_row_leak")
        pd.testing.assert_series_equal(fit.copy_sources, donors)
        self.assertIn(cp, fit.train_ids)
        self.assertIn(cp, fit.classifier_source_ids)
        self.assertCountEqual(fit.duplicate_overlap_ids, [cp, donor, tr_id, hi_id])

        _, fixed=runner.evaluate_case(parts, "duplicate_row_leak", drop_duplicates=True)
        self.assertTrue(fixed.duplicate_overlap_ids.empty)
        self.assertTrue(fixed.train_ids.equals(train.index.drop(tr_id)))
        self.assertFalse(fixed.classifier_source_ids.isin([cp, tr_id]).any())

    def test_scaler_fit_rows(self):
        parts=make_parts()
        train, _=parts["train"]
        dev=pd.concat([parts[k][0] for k in ("train", "internal_val", "holdout_val")])
        test_ids=parts["final_test"][0].index
        with TemporaryDirectory() as tmp, use_splits(parts, Path(tmp)):
            split=runner.load_partitions("wdbc")
        _, leaky=runner.evaluate_case(split, "scaler_leak")
        _, fixed=runner.evaluate_case(split, "scaler_leak", restrict_scaler=True)

        self.assertTrue(leaky.scaler_fit_ids.equals(dev.index))
        self.assertFalse(leaky.scaler_fit_ids.isin(test_ids).any())
        self.assertTrue(fixed.scaler_fit_ids.equals(train.index))
        np.testing.assert_allclose(leaky.scaler.mean_, dev.mean().to_numpy())
        np.testing.assert_allclose(fixed.scaler.mean_, train.mean().to_numpy())

    def test_four_gene_order(self):
        ev=CaseEvaluator(runner.evaluate_case, condition="all_leaks",
                           partitions_by_seed={42: make_parts()}, gene_count=4)
        flags=("selector", "oversampling", "duplicates", "scaler")
        self.assertEqual(ev.original_flags(42), set(flags))

        for i, flag in enumerate(flags):
            with self.subTest(flag=flag):
                bits=tuple(j==i for j in range(4))
                res=ev.evaluate(bits)
                self.assertEqual(res["edits"], bits)
                self.assertEqual(res["per_seed"][42]["flags"], set(flags)-{flag})
                self.assertFalse(res["accepted"])

        full=ev.evaluate((True, True, True, True))
        self.assertEqual(full["edit_count"], 4)
        self.assertEqual(full["per_seed"][42]["flags"], set())
        self.assertTrue(full["structurally_clean"])
        self.assertTrue(full["accepted"])


class LegacyPilotTests(unittest.TestCase):
    def test_signed_pilot_compatibility(self):
        config={"extra_conditions": [], "gap_mode": "signed", "report_repair_outcomes": False}
        with TemporaryDirectory() as tmp, use_splits(make_parts(), Path(tmp)):
            path=runner.run_comparison(mode="pilot", config=config, output_dir=tmp,
                                         search_methods={"exhaustive": exhaustive})
            rows=pd.read_csv(path)

        scored=rows[rows["method"].eq("exhaustive")]
        self.assertEqual(path.name, "pilot.csv")
        self.assertNotIn("drop_duplicates", rows.columns)
        self.assertNotIn("restrict_scaler", rows.columns)
        self.assertEqual(len(scored), 16)
        cols=[
            "condition", "restrict_selector", "restrict_oversampling", "selection_status",
            "edit_count", "internal_balanced_accuracy", "holdout_balanced_accuracy",
            "gap_pp", "mean_gap_reduction_pp",
        ]
        selected=tuple(scored.loc[scored["selected"], cols].itertuples(index=False, name=None))
        #expected rows from the original two-gene runner
        self.assertEqual(selected, (
            ("clean", False, False, "original_clean", 0, 0.5, 1.0, -50.0, 0.0),
            ("feature_selection_leak", False, False, "no_qualifying_repair", 0, 0.5, 1.0, -50.0, 0.0),
            ("oversampling_leak", False, True, "accepted", 1, 0.5, 1.0, -50.0, 50.0),
            ("combined_leak", True, True, "accepted", 2, 0.5, 1.0, -50.0, 50.0),
        ))
        extra=scored[scored["condition"].eq("oversampling_leak")
                       &scored["restrict_selector"]&scored["restrict_oversampling"]]
        self.assertEqual(extra["edit_count"].tolist(), [1])


if __name__=="__main__":
    unittest.main()
