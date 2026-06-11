"""build_japanese_captions のユニットテスト (VLM 推論・画像取得はモック)。"""

import json

import pytest

from scripts.build_japanese_captions import (
    CaptionGenerationError,
    parse_caption_response,
    run_batch,
    select_pending,
)

ARTWORKS = [
    ("aw-1", "http://img.local/aw-1.jpg"),
    ("aw-2", "http://img.local/aw-2.jpg"),
    ("aw-3", "http://img.local/aw-3.jpg"),
]


def make_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def make_checkpoint(captions: dict[str, str], failures: list[str]) -> str:
    return json.dumps(
        {
            "_meta": {
                "generated_at": "2026-06-11T00:00:00",
                "vlm_model": "m",
                "prompt_version": "v1",
                "collection": "c",
            },
            "captions": captions,
            "failures": failures,
        }
    )


class TestSelectPending:
    def test_fresh_run_returns_all(self):
        ids = ["a", "b", "c"]
        assert select_pending(ids, {}, [], force=False) == ["a", "b", "c"]

    def test_skips_generated(self):
        ids = ["a", "b", "c"]
        captions = {"a": "キャプションA"}
        assert select_pending(ids, captions, [], force=False) == ["b", "c"]

    def test_failures_are_retried(self):
        ids = ["a", "b", "c"]
        captions = {"a": "キャプションA", "b": "キャプションB"}
        failures = ["c"]
        assert select_pending(ids, captions, failures, force=False) == ["c"]

    def test_force_regenerates_all(self):
        ids = ["a", "b", "c"]
        captions = {"a": "キャプションA", "b": "キャプションB", "c": "キャプションC"}
        assert select_pending(ids, captions, [], force=True) == ["a", "b", "c"]


class TestParseCaptionResponse:
    def test_returns_content(self):
        assert parse_caption_response(make_response("静かな海の風景画。")) == "静かな海の風景画。"

    def test_strips_think_block(self):
        raw = "<think>これは思考</think>夕暮れの街並みを描いた作品。"
        assert parse_caption_response(make_response(raw)) == "夕暮れの街並みを描いた作品。"

    def test_empty_content_raises(self):
        with pytest.raises(CaptionGenerationError):
            parse_caption_response(make_response(""))

    def test_think_only_content_raises(self):
        with pytest.raises(CaptionGenerationError):
            parse_caption_response(make_response("<think>思考だけで本文なし</think>"))

    def test_no_reasoning_content_fallback(self):
        # reasoning_content にはフォールバックしない (research.md の方針)
        data = {
            "choices": [
                {"message": {"content": "", "reasoning_content": "思考の途中経過"}}
            ]
        }
        with pytest.raises(CaptionGenerationError):
            parse_caption_response(data)


class TestRunBatch:
    def test_fresh_run_generates_all(self, tmp_path):
        out = tmp_path / "captions_ja.json"
        result = run_batch(
            ARTWORKS,
            fetch_image=lambda url: b"img",
            generate_caption=lambda img: "日本語キャプション",
            out_path=out,
            collection="artworks_current",
            vlm_model="test-model",
        )
        assert result == {"generated": 3, "skipped": 0, "failed": 0}

        data = json.loads(out.read_text(encoding="utf-8"))
        assert set(data["captions"]) == {"aw-1", "aw-2", "aw-3"}
        assert data["failures"] == []
        assert data["_meta"]["collection"] == "artworks_current"
        assert data["_meta"]["vlm_model"] == "test-model"
        assert data["_meta"]["prompt_version"]
        assert data["_meta"]["generated_at"]

    def test_resume_skips_generated_and_retries_failures(self, tmp_path):
        out = tmp_path / "captions_ja.json"
        out.write_text(
            make_checkpoint({"aw-1": "既存キャプション"}, ["aw-2"]),
            encoding="utf-8",
        )
        called: list[str] = []

        def generate(img: bytes) -> str:
            called.append("x")
            return "新キャプション"

        fetched: list[str] = []

        def fetch(url: str) -> bytes:
            fetched.append(url)
            return b"img"

        result = run_batch(
            ARTWORKS,
            fetch_image=fetch,
            generate_caption=generate,
            out_path=out,
            collection="c",
            vlm_model="m",
        )
        # aw-1 はスキップ、aw-2 (失敗分) と aw-3 (未処理) のみ生成
        assert result == {"generated": 2, "skipped": 1, "failed": 0}
        assert len(called) == 2
        assert fetched == ["http://img.local/aw-2.jpg", "http://img.local/aw-3.jpg"]

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["captions"]["aw-1"] == "既存キャプション"
        assert data["captions"]["aw-2"] == "新キャプション"
        assert data["captions"]["aw-3"] == "新キャプション"
        assert data["failures"] == []

    def test_force_regenerates_all(self, tmp_path):
        out = tmp_path / "captions_ja.json"
        out.write_text(
            make_checkpoint({"aw-1": "既存", "aw-2": "既存", "aw-3": "既存"}, []),
            encoding="utf-8",
        )
        result = run_batch(
            ARTWORKS,
            fetch_image=lambda url: b"img",
            generate_caption=lambda img: "再生成キャプション",
            out_path=out,
            collection="c",
            vlm_model="m",
            force=True,
        )
        assert result == {"generated": 3, "skipped": 0, "failed": 0}
        data = json.loads(out.read_text(encoding="utf-8"))
        assert all(v == "再生成キャプション" for v in data["captions"].values())

    def test_failure_is_recorded_and_others_continue(self, tmp_path):
        out = tmp_path / "captions_ja.json"

        def generate(img: bytes) -> str:
            if img == b"img-aw-2":
                raise CaptionGenerationError("empty response")
            return "日本語キャプション"

        result = run_batch(
            ARTWORKS,
            fetch_image=lambda url: f"img-{url.rsplit('/', 1)[1].split('.')[0]}".encode(),
            generate_caption=generate,
            out_path=out,
            collection="c",
            vlm_model="m",
        )
        assert result == {"generated": 2, "skipped": 0, "failed": 1}
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "aw-2" not in data["captions"]
        assert data["failures"] == ["aw-2"]

    def test_fetch_failure_is_recorded(self, tmp_path):
        out = tmp_path / "captions_ja.json"

        def fetch(url: str) -> bytes:
            raise OSError("connection refused")

        result = run_batch(
            ARTWORKS[:1],
            fetch_image=fetch,
            generate_caption=lambda img: "x",
            out_path=out,
            collection="c",
            vlm_model="m",
        )
        assert result == {"generated": 0, "skipped": 0, "failed": 1}
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["failures"] == ["aw-1"]

    def test_success_after_retry_clears_failure(self, tmp_path):
        # 失敗 → 再実行で成功したら failures から除去される
        out = tmp_path / "captions_ja.json"
        out.write_text(
            make_checkpoint({"aw-1": "既存", "aw-3": "既存"}, ["aw-2"]),
            encoding="utf-8",
        )
        result = run_batch(
            ARTWORKS,
            fetch_image=lambda url: b"img",
            generate_caption=lambda img: "復活キャプション",
            out_path=out,
            collection="c",
            vlm_model="m",
        )
        assert result == {"generated": 1, "skipped": 2, "failed": 0}
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["captions"]["aw-2"] == "復活キャプション"
        assert data["failures"] == []
