"""result-calc.py の純粋関数テスト。OCRモデルや重い依存なしで回せる。

実行: python3 -m unittest test_result_calc -v
"""

import importlib.util
import pathlib
import unittest

_spec = importlib.util.spec_from_file_location(
    "result_calc", pathlib.Path(__file__).with_name("result-calc.py"))
result_calc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(result_calc)


class TestComputeScore(unittest.TestCase):
    def test_score(self):
        self.assertEqual(
            result_calc.compute_score([1234, 56, 7, 0, 0]), 3821)

    def test_all_perfect(self):
        self.assertEqual(
            result_calc.compute_score([1000, 0, 0, 0, 0]), 3000)

    def test_bad_miss_do_not_count(self):
        self.assertEqual(
            result_calc.compute_score([100, 10, 5, 3, 2]), 325)


class TestIsValidCounts(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(result_calc.is_valid_counts([1234, 56, 7, 0, 0]))

    def test_perfect_zero_rejected(self):
        self.assertFalse(result_calc.is_valid_counts([0, 0, 0, 0, 0]))

    def test_great_too_large_rejected(self):
        # GREAT が PERFECT の1.5倍以上は誤読として棄却
        self.assertFalse(result_calc.is_valid_counts([100, 150, 0, 0, 0]))
        self.assertTrue(result_calc.is_valid_counts([100, 149, 0, 0, 0]))

    def test_too_few_rejected(self):
        self.assertFalse(result_calc.is_valid_counts([100, 10]))


class TestSelectCandidate(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(result_calc.select_candidate([]))

    def test_single_high_confidence(self):
        selected = result_calc.select_candidate(
            [([1234, 56, 7, 0, 0], 0.95, "fixed[0]")])
        self.assertEqual(selected[0], [1234, 56, 7, 0, 0])
        self.assertEqual(selected[2], "fixed[0]")

    def test_single_low_confidence_rejected(self):
        # 低信頼度しか無ければ誤値を返さず失敗にする
        self.assertIsNone(result_calc.select_candidate(
            [([1234, 56, 7, 0, 0], 0.4, "fixed[0]")]))

    def test_agreement_beats_confidence(self):
        # 前処理を変えて2回一致した値が、1回だけの高信頼度候補に勝つ
        selected = result_calc.select_candidate([
            ([1234, 56, 7, 0, 0], 0.6, "fixed[0]"),
            ([1234, 21, 7, 0, 0], 0.99, "fixed[1]"),
            ([1234, 56, 7, 0, 0], 0.55, "fixed[2]"),
        ])
        self.assertEqual(selected[0], [1234, 56, 7, 0, 0])

    def test_agreed_low_confidence_accepted(self):
        selected = result_calc.select_candidate([
            ([1234, 56, 7, 0, 0], 0.35, "fixed[0]"),
            ([1234, 56, 7, 0, 0], 0.32, "lenient"),
        ])
        self.assertEqual(selected[0], [1234, 56, 7, 0, 0])

    def test_invalid_candidates_filtered(self):
        selected = result_calc.select_candidate([
            ([0, 0, 0, 0, 0], 0.99, "fixed[0]"),
            ([100, 200, 0, 0, 0], 0.99, "fixed[1]"),
            ([1234, 56, 7, 0, 0], 0.9, "fixed[2]"),
        ])
        self.assertEqual(selected[0], [1234, 56, 7, 0, 0])


class TestLabelPositions(unittest.TestCase):
    def test_pair_by_x_proximity(self):
        perfects = [(100, 500, 80, 20), (400, 500, 80, 20)]
        misses = [(405, 700, 60, 20), (105, 700, 60, 20)]
        pairs = result_calc.pair_label_positions(perfects, misses)
        self.assertEqual(pairs, [((100, 500, 80, 20), (105, 700, 60, 20)),
                                 ((400, 500, 80, 20), (405, 700, 60, 20))])

    def test_pair_missing_miss_does_not_shift(self):
        # 片方欠けても以降の対がずれない
        perfects = [(100, 500, 80, 20), (400, 500, 80, 20),
                    (700, 500, 80, 20)]
        misses = [(105, 700, 60, 20), (705, 700, 60, 20)]
        pairs = result_calc.pair_label_positions(perfects, misses)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[1][0], (700, 500, 80, 20))
        self.assertEqual(pairs[1][1], (705, 700, 60, 20))

    def test_merge_only_non_overlapping(self):
        existing = [(100, 500, 80, 20), (700, 500, 80, 20)]
        supplement = [(110, 505, 80, 20), (400, 500, 80, 20)]
        merged = result_calc.merge_label_positions(existing, supplement)
        self.assertEqual([p[0] for p in merged], [100, 400, 700])

    def test_label_region_geometry(self):
        region = result_calc.label_region((100, 500, 80, 20),
                                          (105, 700, 60, 20))
        # base_length = (700+20)-500 = 220
        self.assertEqual(region, (78, 478, 286, 264))


class TestFixedParams(unittest.TestCase):
    def test_ten_deterministic_params(self):
        self.assertEqual(len(result_calc.FIXED_PREPROCESS_PARAMS), 10)
        for params in result_calc.FIXED_PREPROCESS_PARAMS:
            self.assertEqual(
                set(params),
                {"threshold", "blur_ksize", "contrast", "resize_ratio"})


if __name__ == "__main__":
    unittest.main()
