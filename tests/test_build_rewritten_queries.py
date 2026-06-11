"""build_rewritten_queries のユニットテスト (QueryRewriter はモック)。"""

import json

from scripts.build_rewritten_queries import build_rewritten_queries, save_rewritten_queries

EVAL_QUERIES = [
    {"id": "q01", "query": "海の絵"},
    {"id": "q02", "query": "夜の情景"},
]


class FakeRewriter:
    """成功/失敗を制御できる QueryRewriter 代替。"""

    def __init__(self, mapping: dict[str, str | None]) -> None:
        self._mapping = mapping

    def rewrite(self, query: str) -> str | None:
        return self._mapping.get(query)


class TestBuildRewrittenQueries:
    def test_successful_rewrite(self):
        rewriter = FakeRewriter(
            {
                "海の絵": "A painting of the sea. sea, ocean",
                "夜の情景": "A night scene. night, dark",
            }
        )
        result = build_rewritten_queries(EVAL_QUERIES, rewriter)
        assert result == {
            "q01": {
                "original": "海の絵",
                "rewritten": "A painting of the sea. sea, ocean",
                "fallback": False,
            },
            "q02": {
                "original": "夜の情景",
                "rewritten": "A night scene. night, dark",
                "fallback": False,
            },
        }

    def test_failure_falls_back_to_original(self):
        # 書き換え失敗 (None) は元クエリをフォールバックとして記録 (本番挙動と一致)
        rewriter = FakeRewriter({"海の絵": "A painting of the sea."})
        result = build_rewritten_queries(EVAL_QUERIES, rewriter)
        assert result["q02"] == {
            "original": "夜の情景",
            "rewritten": "夜の情景",
            "fallback": True,
        }
        assert result["q01"]["fallback"] is False


class TestSaveRewrittenQueries:
    def test_file_structure(self, tmp_path):
        out = tmp_path / "rewritten.json"
        queries = {
            "q01": {"original": "海の絵", "rewritten": "A sea painting.", "fallback": False},
        }
        save_rewritten_queries(out, queries, rewrite_model="test-model")

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["_meta"]["rewrite_model"] == "test-model"
        assert data["_meta"]["generated_at"]
        assert data["queries"] == queries
