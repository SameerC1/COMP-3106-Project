import unittest
from types import SimpleNamespace
import pandas as pd
from checker import detect_leaks
from repair_search import SEARCH_METHODS, SPACE

class SearchTests(unittest.TestCase):
    def test_budgets(self):
        for name, search in SEARCH_METHODS.items():
            for budget in ([4] if name == 'exhaustive' else range(1, 5)):
                for seed in range(10):
                    calls = []
                    def score(c):
                        calls.append(c)
                        return dict(edits=c, accepted=all(c), trace_clean=all(c),
                                    mean_gap_reduction_pp=sum(c), mean_holdout_change_pp=0,
                                    edit_count=sum(c))
                    result = search(score, seed=seed, budget=budget)
                    self.assertEqual(len(calls), budget)
                    self.assertEqual(len(set(calls)), budget)
                    self.assertTrue(set(calls).issubset(SPACE))
                    if budget == 4:
                        self.assertEqual(result['edits'], (True, True))
    def test_clean_original(self):
        for search in SEARCH_METHODS.values():
            def score(c):
                return dict(edits=c, accepted=False, trace_clean=True,
                            mean_gap_reduction_pp=0, mean_holdout_change_pp=0, edit_count=0)
            self.assertIsNone(search(score))

class CheckerTests(unittest.TestCase):
    def test_four_conditions(self):
        for a,b in SPACE:
            fitted = SimpleNamespace(selector_fit_ids=pd.Index([1,2,3] if a else [1,2]),
                                     classifier_source_ids=pd.Index([1,2,3] if b else [1,2,2]))
            expected = {stage for stage, flag in [('selector',a),('oversampling',b)] if flag}
            self.assertEqual(detect_leaks(fitted, [1,2]), expected)
    def test_missing_trace(self):
        fitted = SimpleNamespace(selector_fit_ids=pd.Index([]), classifier_source_ids=pd.Index([1]))
        self.assertEqual(detect_leaks(fitted,[1,2]), {'selector','oversampling'})

if __name__ == '__main__':
    unittest.main()
