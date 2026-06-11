"""eval_metrics 共有モジュールのテスト。

期待値は移動前の scripts/eval_search.py 内実装から採取した値
(移動リファクタの回帰ガード。ロジック変更禁止)。
"""

import math

import pytest

from scripts.eval_metrics import aggregate, ndcg_at_k, precision_at_k, recall_at_k

RANKED = ["a", "b", "c", "d", "e", "f"]


class TestPrecisionAtK:
    def test_hit_top(self):
        assert precision_at_k(RANKED, {"a", "c"}, 3) == pytest.approx(0.6666666666666666)

    def test_partial(self):
        assert precision_at_k(RANKED, {"b", "z"}, 5) == pytest.approx(0.2)

    def test_no_hit(self):
        assert precision_at_k(RANKED, {"x", "y"}, 10) == 0.0

    def test_many_relevant(self):
        assert precision_at_k(RANKED, set("abcdefgh"), 3) == 1.0

    def test_empty_ranked(self):
        assert precision_at_k([], {"a"}, 10) == 0.0


class TestRecallAtK:
    def test_capped_denominator(self):
        # capped recall: 分母は min(|relevant|, k)
        assert recall_at_k(RANKED, set("abcdefgh"), 3) == 1.0

    def test_hit_top(self):
        assert recall_at_k(RANKED, {"a", "c"}, 3) == 1.0

    def test_partial(self):
        assert recall_at_k(RANKED, {"b", "z"}, 5) == pytest.approx(0.5)

    def test_empty_relevant(self):
        assert recall_at_k(RANKED, set(), 10) == 0.0

    def test_empty_ranked(self):
        assert recall_at_k([], {"a"}, 10) == 0.0


class TestNdcgAtK:
    def test_hit_top(self):
        assert ndcg_at_k(RANKED, {"a", "c"}, 3) == pytest.approx(0.9197207891481876)

    def test_partial(self):
        assert ndcg_at_k(RANKED, {"b", "z"}, 5) == pytest.approx(0.38685280723454163)

    def test_no_hit(self):
        assert ndcg_at_k(RANKED, {"x", "y"}, 10) == 0.0

    def test_perfect(self):
        assert ndcg_at_k(RANKED, set("abcdefgh"), 3) == 1.0

    def test_empty_ranked(self):
        assert ndcg_at_k([], {"a"}, 10) == 0.0

    def test_rank_position_matters(self):
        # 同じ 1 ヒットでも上位の方が nDCG が高い
        assert ndcg_at_k(["a", "x"], {"a"}, 2) > ndcg_at_k(["x", "a"], {"a"}, 2)

    def test_second_position_value(self):
        # 正解 1 件が 2 位: dcg = 1/log2(3), idcg = 1/log2(2) = 1
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(1.0 / math.log2(3))


class TestAggregate:
    def test_mean(self):
        rows = [
            {"precision": 0.5, "recall": 1.0, "ndcg": 0.75},
            {"precision": 0.0, "recall": 0.25, "ndcg": 0.5},
        ]
        assert aggregate(rows) == {
            "precision": 0.25,
            "recall": 0.625,
            "ndcg": 0.625,
            "n": 2,
        }

    def test_empty(self):
        assert aggregate([]) == {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "n": 0}


class TestEvalSearchUsesSharedModule:
    """eval_search.py が共有モジュールへ切り替わっていることの担保。"""

    def test_eval_search_imports_shared_functions(self):
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "eval_search_module", Path("scripts/eval_search.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        import scripts.eval_metrics as shared

        assert mod.precision_at_k is shared.precision_at_k
        assert mod.recall_at_k is shared.recall_at_k
        assert mod.ndcg_at_k is shared.ndcg_at_k
        assert mod.aggregate is shared.aggregate
