"""eval_caption_embedding のユニットテスト (モデル推論はモック)。"""

import json

import numpy as np
import pytest

from scripts.eval_caption_embedding import (
    EvalConfig,
    MissingCaptionError,
    apply_prefix,
    evaluate_config,
    load_configs,
    load_ja_captions,
    rank_all,
    resolve_query_sets,
)


def make_config(**overrides) -> EvalConfig:
    base = {
        "config_id": "test-en",
        "backend": "sentence_transformers",
        "model_id": "test/model",
        "caption_lang": "en",
        "query_prefix": "",
        "doc_prefix": "",
    }
    base.update(overrides)
    return EvalConfig(**base)


class TestLoadConfigs:
    def test_loads_external_config_file(self, tmp_path):
        path = tmp_path / "configs.json"
        path.write_text(
            json.dumps(
                {
                    "configs": [
                        {
                            "config_id": "e5-large-en",
                            "backend": "sentence_transformers",
                            "model_id": "intfloat/multilingual-e5-large",
                            "caption_lang": "en",
                            "query_prefix": "query: ",
                            "doc_prefix": "passage: ",
                        },
                        {
                            "config_id": "siglip2-en-baseline",
                            "backend": "siglip2_service",
                            "model_id": "siglip2",
                            "caption_lang": "en",
                            "query_prefix": "",
                            "doc_prefix": "",
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        configs = load_configs(path)
        assert len(configs) == 2
        assert configs[0] == EvalConfig(
            config_id="e5-large-en",
            backend="sentence_transformers",
            model_id="intfloat/multilingual-e5-large",
            caption_lang="en",
            query_prefix="query: ",
            doc_prefix="passage: ",
        )
        assert configs[1].backend == "siglip2_service"


class TestApplyPrefix:
    def test_prepends_prefix(self):
        assert apply_prefix(["海の絵", "夜景"], "検索クエリ: ") == [
            "検索クエリ: 海の絵",
            "検索クエリ: 夜景",
        ]

    def test_empty_prefix_keeps_text(self):
        assert apply_prefix(["a sea painting"], "") == ["a sea painting"]


class TestRankAll:
    def test_synthetic_vectors_rank_by_cosine(self):
        # d1=[1,0], d2=[0,1], d3=[0.7,0.7] / q=[1,0.1] -> d1, d3, d2 の順
        doc_vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
        query_vecs = np.array([[1.0, 0.1]])
        rankings = rank_all(doc_vecs, query_vecs, ["d1", "d2", "d3"])
        assert rankings == [["d1", "d3", "d2"]]

    def test_normalization_removes_magnitude_bias(self):
        # 大きいノルムでも方向が違えば上位にならない (正規化の検証)
        doc_vecs = np.array([[0.0, 100.0], [0.5, 0.0]])
        query_vecs = np.array([[1.0, 0.0]])
        rankings = rank_all(doc_vecs, query_vecs, ["big-orthogonal", "small-aligned"])
        assert rankings == [["small-aligned", "big-orthogonal"]]

    def test_multiple_queries(self):
        doc_vecs = np.array([[1.0, 0.0], [0.0, 1.0]])
        query_vecs = np.array([[1.0, 0.0], [0.0, 1.0]])
        rankings = rank_all(doc_vecs, query_vecs, ["dx", "dy"])
        assert rankings == [["dx", "dy"], ["dy", "dx"]]


class TestResolveQuerySets:
    def test_en_config_gets_raw_and_rewritten(self):
        assert resolve_query_sets("en", "both") == ["raw", "rewritten"]

    def test_ja_config_gets_raw_only(self):
        # rewritten (英語書き換え) は ja 構成に適用しない (非対称マトリクス)
        assert resolve_query_sets("ja", "both") == ["raw"]

    def test_ja_config_rewritten_only_is_empty(self):
        assert resolve_query_sets("ja", "rewritten") == []

    def test_explicit_raw(self):
        assert resolve_query_sets("en", "raw") == ["raw"]
        assert resolve_query_sets("ja", "raw") == ["raw"]

    def test_en_rewritten_only(self):
        assert resolve_query_sets("en", "rewritten") == ["rewritten"]


class TestLoadJaCaptions:
    def test_loads_captions_for_all_docs(self, tmp_path):
        path = tmp_path / "captions_ja.json"
        path.write_text(
            json.dumps(
                {
                    "_meta": {"generated_at": "2026-06-11T00:00:00"},
                    "captions": {"aw-1": "海の絵。", "aw-2": "夜景。"},
                    "failures": [],
                }
            ),
            encoding="utf-8",
        )
        captions = load_ja_captions(path, ["aw-1", "aw-2"])
        assert captions == {"aw-1": "海の絵。", "aw-2": "夜景。"}

    def test_missing_caption_raises(self, tmp_path):
        # 公平性インバリアント: 欠損があれば即時エラーで中断
        path = tmp_path / "captions_ja.json"
        path.write_text(
            json.dumps(
                {
                    "_meta": {},
                    "captions": {"aw-1": "海の絵。"},
                    "failures": ["aw-2"],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(MissingCaptionError, match="aw-2"):
            load_ja_captions(path, ["aw-1", "aw-2"])

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(MissingCaptionError):
            load_ja_captions(tmp_path / "nope.json", ["aw-1"])


class FakeEmbedder:
    """テキスト→固定ベクトルの決定論的埋め込み。呼び出しを記録する。"""

    device = "fake"

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([self._mapping[t] for t in texts])


class TestEvaluateConfig:
    def test_prefix_ranking_and_scoring(self):
        # プレフィックス付きテキストのみ mapping に登録 →
        # プレフィックスが付与されなければ KeyError で落ちる
        config = make_config(query_prefix="Q: ", doc_prefix="D: ")
        embedder = FakeEmbedder(
            {
                "D: sea painting": [1.0, 0.0],
                "D: night scene": [0.0, 1.0],
                "Q: 海の絵": [1.0, 0.1],
            }
        )
        documents = [("aw-sea", "sea painting"), ("aw-night", "night scene")]
        query_sets = {
            "raw": [
                {
                    "id": "q01",
                    "text": "海の絵",
                    "query": "海の絵",
                    "type": "tag_hit",
                    "relevant_ids": ["aw-sea"],
                }
            ]
        }
        results = evaluate_config(
            config, documents, query_sets, embedder=embedder, k=2
        )
        per_query = results["raw"]["per_query"]
        assert len(per_query) == 1
        # 正解 aw-sea が 1 位 → 全指標満点 (P@2 は 1/2)
        assert per_query[0]["precision"] == pytest.approx(0.5)
        assert per_query[0]["recall"] == pytest.approx(1.0)
        assert per_query[0]["ndcg"] == pytest.approx(1.0)
        summary = results["raw"]["summary"]
        assert summary["overall"]["n"] == 1
        assert summary["tag_hit"]["n"] == 1
        assert summary["tag_miss"]["n"] == 0

    def test_doc_embedding_computed_once_across_query_sets(self):
        config = make_config()
        embedder = FakeEmbedder(
            {
                "sea painting": [1.0, 0.0],
                "海の絵": [1.0, 0.0],
                "a sea artwork": [1.0, 0.0],
            }
        )
        documents = [("aw-sea", "sea painting")]
        base = {"id": "q01", "query": "海の絵", "type": "tag_miss", "relevant_ids": ["aw-sea"]}
        query_sets = {
            "raw": [{**base, "text": "海の絵"}],
            "rewritten": [{**base, "text": "a sea artwork"}],
        }
        evaluate_config(config, documents, query_sets, embedder=embedder, k=1)
        # 呼び出し: 文書 1 回 + クエリセット 2 回 = 3 回 (文書はセット間で再利用)
        doc_calls = [c for c in embedder.calls if c == ["sea painting"]]
        assert len(doc_calls) == 1
        assert len(embedder.calls) == 3
