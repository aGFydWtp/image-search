"""QueryRewriter のユニットテスト。

LM Studio API 呼び出しをモックして、書き換え成功・タイムアウト・接続失敗・
空応答・不正形式の各分岐で例外を漏らさないことを検証する。
"""

import logging
from unittest.mock import MagicMock, patch

import httpx

from services.search.query_rewriter import QueryRewriter


def _make_settings(
    rewrite_model: str = "",
    lm_studio_model: str = "",
    rewrite_timeout_s: float = 5.0,
) -> MagicMock:
    settings = MagicMock()
    settings.lm_studio_url = "http://localhost:1234"
    settings.lm_studio_model = lm_studio_model
    settings.rewrite_model = rewrite_model
    settings.rewrite_timeout_s = rewrite_timeout_s
    return settings


def _make_response(content: str | None, reasoning_content: str | None = None) -> MagicMock:
    message: dict[str, object] = {}
    if content is not None:
        message["content"] = content
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status = MagicMock()
    response.json.return_value = {"choices": [{"message": message}]}
    return response


class TestRewriteSuccess:
    """書き換え成功パス。"""

    def test_returns_rewritten_text(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("A serene landscape with soft green hills.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            result = rewriter.rewrite("やさしい緑の丘の風景")

        assert result == "A serene landscape with soft green hills."

    def test_sends_query_in_user_message(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("A calm sea.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            rewriter.rewrite("穏やかな海")

        body = mock_http.post.call_args.kwargs["json"]
        user_messages = [m for m in body["messages"] if m["role"] == "user"]
        assert any("穏やかな海" in str(m["content"]) for m in user_messages)

    def test_user_message_requests_no_think(self) -> None:
        """Qwen3 系 thinking モデルの思考を抑止する /no_think ソフトスイッチを送る。

        思考が max_tokens を使い切ると content が空になり書き換え不能になるため
        (LM Studio 実機で確認)。非対応モデルには無害なテキストとして無視される。
        """
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("A calm sea.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            rewriter.rewrite("海")

        body = mock_http.post.call_args.kwargs["json"]
        user_messages = [m for m in body["messages"] if m["role"] == "user"]
        assert any("/no_think" in str(m["content"]) for m in user_messages)

    def test_strips_think_tags(self) -> None:
        """thinking モデルの <think> ブロックを除去して本文のみ返す。"""
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response(
            "<think>The user wants a calm scene.</think>A calm blue seascape."
        )

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            result = rewriter.rewrite("穏やかな海")

        assert result == "A calm blue seascape."

    def test_uses_rewrite_model_when_configured(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings(rewrite_model="qwen3-4b"))
        mock_response = _make_response("A calm sea.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            rewriter.rewrite("海")

        assert mock_http.post.call_args.kwargs["json"]["model"] == "qwen3-4b"

    def test_falls_back_to_lm_studio_model(self) -> None:
        """rewrite_model が空なら lm_studio_model を流用する。"""
        rewriter = QueryRewriter(
            settings=_make_settings(rewrite_model="", lm_studio_model="qwen2.5-vl")
        )
        mock_response = _make_response("A calm sea.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            rewriter.rewrite("海")

        assert mock_http.post.call_args.kwargs["json"]["model"] == "qwen2.5-vl"

    def test_omits_model_when_both_empty(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("A calm sea.")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            rewriter.rewrite("海")

        assert "model" not in mock_http.post.call_args.kwargs["json"]


class TestRewriteFailureReturnsNone:
    """失敗分岐はすべて None を返し、例外を漏らさない。"""

    def test_timeout_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.side_effect = httpx.TimeoutException("timed out")
            assert rewriter.rewrite("海") is None

    def test_connect_error_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.side_effect = httpx.ConnectError("Connection refused")
            assert rewriter.rewrite("海") is None

    def test_http_status_error_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        error_response = MagicMock()
        error_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=MagicMock(), response=MagicMock()
        )

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = error_response
            assert rewriter.rewrite("海") is None

    def test_empty_content_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            assert rewriter.rewrite("海") is None

    def test_whitespace_only_content_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("   \n  ")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            assert rewriter.rewrite("海") is None

    def test_think_only_response_returns_none(self) -> None:
        """thinking 応答のみで本文が空の場合は不正形式として None。"""
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("<think>I am still thinking...</think>")

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            assert rewriter.rewrite("海") is None

    def test_reasoning_only_response_returns_none(self) -> None:
        """content が空で reasoning_content に CoT が残る応答 (思考が max_tokens を
        使い切ったケース) は、CoT を書き換え結果として流用せず None を返す。"""
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response(
            "", reasoning_content="Thinking Process:\n1. Analyze the request..."
        )

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            assert rewriter.rewrite("海") is None

    def test_missing_choices_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"error": "model not loaded"}

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.return_value = mock_response
            assert rewriter.rewrite("海") is None

    def test_unexpected_exception_returns_none(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())

        with patch.object(rewriter, "_http_client") as mock_http:
            mock_http.post.side_effect = RuntimeError("boom")
            assert rewriter.rewrite("海") is None


class TestTimeoutConfiguration:
    """タイムアウト設定値を超えてブロックしない (httpx タイムアウトに反映)。"""

    def test_http_client_uses_configured_timeout(self) -> None:
        with patch("services.search.query_rewriter.httpx.Client") as mock_client_cls:
            QueryRewriter(settings=_make_settings(rewrite_timeout_s=2.5))

        assert mock_client_cls.call_args.kwargs["timeout"] == 2.5


class TestStructuredLogging:
    """書き換えの成否・所要時間を構造化ログに記録する。"""

    def test_logs_success_event(self, caplog) -> None:
        rewriter = QueryRewriter(settings=_make_settings())
        mock_response = _make_response("A calm sea.")

        with (
            caplog.at_level(logging.INFO, logger="services.search.query_rewriter"),
            patch.object(rewriter, "_http_client") as mock_http,
        ):
            mock_http.post.return_value = mock_response
            rewriter.rewrite("海")

        records = [r for r in caplog.records if getattr(r, "event", "") == "query_rewrite"]
        assert len(records) == 1
        assert records[0].success is True
        assert records[0].duration_ms >= 0

    def test_logs_failure_event(self, caplog) -> None:
        rewriter = QueryRewriter(settings=_make_settings())

        with (
            caplog.at_level(logging.WARNING, logger="services.search.query_rewriter"),
            patch.object(rewriter, "_http_client") as mock_http,
        ):
            mock_http.post.side_effect = httpx.ConnectError("refused")
            rewriter.rewrite("海")

        records = [r for r in caplog.records if getattr(r, "event", "") == "query_rewrite"]
        assert len(records) == 1
        assert records[0].success is False


class TestResourceManagement:
    def test_close_closes_http_client(self) -> None:
        rewriter = QueryRewriter(settings=_make_settings())

        with patch.object(rewriter, "_http_client") as mock_http:
            rewriter.close()
            mock_http.close.assert_called_once()
