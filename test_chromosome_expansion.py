
import unittest
from types import SimpleNamespace

import pandas as pd

from checker import detect_leaks
from repair_search import SEARCH_METHODS, make_space
from repair_rules import repair_edits


class ExpandedSearchTests(unittest.TestCase):

    def test_search_space(self):
        for gene_count in (1, 2, 3, 4, 5):
            space = make_space(gene_count)

            self.assertEqual(len(space), 2 ** gene_count)
            self.assertEqual(len(set(space)), len(space))

            for candidate in space:
                self.assertEqual(len(candidate), gene_count)

    def test_four_gene_budgets(self):
        space = make_space(4)

        for name, search in SEARCH_METHODS.items():
            budgets = [16] if name == 'exhaustive' else range(1, 17)

            for budget in budgets:
                for seed in range(5):
                    calls = []

                    def score(c):
                        calls.append(c)

                        return dict(
                            edits=c,
                            accepted=all(c),
                            trace_clean=all(c),
                            mean_gap_reduction_pp=sum(c),
                            mean_holdout_change_pp=0,
                            edit_count=sum(c)
                        )

                    result = search(
                        score,
                        seed=seed,
                        budget=budget,
                        gene_count=4
                    )

                    self.assertEqual(len(calls), budget)
                    self.assertEqual(len(set(calls)), budget)
                    self.assertTrue(set(calls).issubset(space))

                    if budget == 16:
                        self.assertEqual(
                            result['edits'],
                            (True, True, True, True)
                        )

    def test_clean_original(self):
        for search in SEARCH_METHODS.values():

            def score(c):
                return dict(
                    edits=c,
                    accepted=False,
                    trace_clean=True,
                    mean_gap_reduction_pp=0,
                    mean_holdout_change_pp=0,
                    edit_count=sum(c)
                )

            result = search(
                score,
                budget=16,
                gene_count=4
            )

            self.assertIsNone(result)

    def test_invalid_budget(self):
        for search in SEARCH_METHODS.values():
            with self.assertRaises(ValueError):
                search(
                    lambda c: None,
                    budget=17,
                    gene_count=4
                )


class ExpandedCheckerTests(unittest.TestCase):

    def test_all_leakage_combinations(self):
        for a, b, c, d in make_space(4):

            fitted = SimpleNamespace(
                selector_fit_ids=pd.Index(
                    [1, 2, 3] if a else [1, 2]
                ),
                classifier_source_ids=pd.Index(
                    [1, 2, 3] if b else [1, 2, 2]
                ),
                duplicate_overlap_ids=pd.Index(
                    [1, 3] if c else []
                ),
                scaler=object(),
                scaler_fit_ids=pd.Index(
                    [1, 2, 3] if d else [1, 2]
                )
            )

            expected = {
                stage
                for stage, flag in [
                    ('selector', a),
                    ('oversampling', b),
                    ('duplicates', c),
                    ('scaler', d)
                ]
                if flag
            }

            self.assertEqual(
                detect_leaks(fitted, [1, 2]),
                expected
            )

    def test_absent_scaler(self):
        fitted = SimpleNamespace(
            selector_fit_ids=pd.Index([1, 2]),
            classifier_source_ids=pd.Index([1, 2, 2]),
            scaler=None,
            scaler_fit_ids=None,
            duplicate_overlap_ids=pd.Index([])
        )

        self.assertEqual(detect_leaks(fitted, [1, 2]), set())

    def test_missing_scaler_trace(self):
        fitted = SimpleNamespace(
            selector_fit_ids=pd.Index([1, 2]),
            classifier_source_ids=pd.Index([1, 2]),
            scaler=object(),
            scaler_fit_ids=None,
            duplicate_overlap_ids=pd.Index([])
        )

        self.assertEqual(
            detect_leaks(fitted, [1, 2]),
            {'scaler'}
        )

    def test_repeated_scaler_ids(self):
        fitted = SimpleNamespace(
            selector_fit_ids=pd.Index([1, 2]),
            classifier_source_ids=pd.Index([1, 2]),
            scaler=object(),
            scaler_fit_ids=pd.Index([1, 2, 2]),
            duplicate_overlap_ids=pd.Index([])
        )

        self.assertEqual(
            detect_leaks(fitted, [1, 2]),
            {'scaler'}
        )

    def test_missing_scaler_training_ids(self):
        fitted = SimpleNamespace(
            selector_fit_ids=pd.Index([1, 2]),
            classifier_source_ids=pd.Index([1, 2]),
            scaler=object(),
            scaler_fit_ids=pd.Index([1]),
            duplicate_overlap_ids=pd.Index([])
        )

        self.assertEqual(
            detect_leaks(fitted, [1, 2]),
            {'scaler'}
        )


class ExpandedRepairRuleTests(unittest.TestCase):

    def test_all_repair_combinations(self):
        stages = (
            'selector',
            'oversampling',
            'duplicates',
            'scaler'
        )

        for candidate in make_space(4):
            flags = {
                stage
                for stage, enabled in zip(stages, candidate)
                if enabled
            }

            self.assertEqual(
                repair_edits(flags, gene_count=4),
                candidate
            )

    def test_backward_compatibility(self):
        self.assertEqual(
            repair_edits({'selector'}),
            (True, False)
        )


if __name__ == '__main__':
    unittest.main()
