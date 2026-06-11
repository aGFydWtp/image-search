"""QueryRewriter: 日本語クエリを英語キャプション風記述へ書き換える。

LM Studio (OpenAI 互換 API) をテキスト専用で呼び出す。LLM はオプショナル依存で
あり、接続失敗・タイムアウト・空応答・例外時は None を返して呼び出し側が
元クエリで検索を継続する (検索可用性を最優先)。/readyz の判定には関与しない。
"""

import logging
import re
import time
from typing import Any

import httpx

from shared.config import Settings

logger = logging.getLogger(__name__)

# インデックス済みキャプション (VLM が生成する 1-2 文の英語視覚記述) の文体に
# 寄せて書き換えさせる。検索意図 (モチーフ・雰囲気・様式・色) の保持を指示し、
# few-shot 例で出力形式を固定する。
_SYSTEM_PROMPT = """\
You rewrite Japanese artwork search queries into English image captions.

The search index contains English captions of artworks written in this style:
1-2 short sentences of visual description, followed by key visual keywords.
Rewrite the user's Japanese query into that caption style, preserving the
search intent: motifs (objects/scenes), mood/atmosphere, art style, and colors.

Rules:
- Output ONLY the rewritten English text, no explanations, no quotes.
- Keep it to 1-2 sentences plus a few keywords.
- Do not invent motifs or colors that are not implied by the query.

Examples:
Query: やさしい感じで、緑と金が入っていて、空っぽい作品
Output: A gentle, serene artwork with green and gold tones and an open sky-like emptiness. soft, calm, green, gold, sky

Query: 夜の街のネオンがきらきらしてる絵
Output: A night city scene glowing with sparkling neon lights. night, cityscape, neon, dark background

Query: 穏やかな青い海
Output: A calm blue sea under a quiet sky. calm, blue, sea, ocean, tranquil"""

_MAX_TOKENS = 256


class QueryRewriter:
    """LM Studio (OpenAI 互換 chat API) によるテキスト専用クエリ書き換え。"""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.lm_studio_url
        # rewrite_model が空なら既存 VLM モデル設定を流用する。
        self._model = settings.rewrite_model or settings.lm_studio_model
        self._http_client = httpx.Client(timeout=settings.rewrite_timeout_s)

    def close(self) -> None:
        """HTTPクライアントをクローズする。"""
        self._http_client.close()

    def rewrite(self, query: str) -> str | None:
        """日本語クエリを英語キャプション風記述に書き換える。

        Returns: 書き換え後テキスト。失敗時は None (例外は送出しない)。
        """
        started = time.perf_counter()
        rewritten: str | None = None
        error: str | None = None
        try:
            rewritten = self._call_api(query)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

        duration_ms = (time.perf_counter() - started) * 1000
        if rewritten:
            logger.info(
                "query rewritten",
                extra={
                    "event": "query_rewrite",
                    "success": True,
                    "original_query": query,
                    "rewritten_query": rewritten,
                    "duration_ms": duration_ms,
                },
            )
        else:
            logger.warning(
                "query rewrite failed, continuing with original query",
                extra={
                    "event": "query_rewrite",
                    "success": False,
                    "original_query": query,
                    "error": error or "empty response",
                    "duration_ms": duration_ms,
                },
            )
        return rewritten

    def _call_api(self, query: str) -> str | None:
        """chat/completions を呼び出し、書き換えテキストを抽出する。

        空応答・不正形式は None を返す (リトライしない — オンラインパスのため)。
        """
        url = f"{self._base_url}/v1/chat/completions"
        body: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                # /no_think: Qwen3 系 thinking モデルの思考を抑止するソフトスイッチ。
                # 思考が max_tokens を使い切ると content が空になり書き換え不能になる
                # (LM Studio 実機確認)。非対応モデルには無害なテキストとして無視される。
                {"role": "user", "content": f"Query: {query}\nOutput: /no_think"},
            ],
            "temperature": 0.2,
            "max_tokens": _MAX_TOKENS,
        }
        if self._model:
            body["model"] = self._model

        response = self._http_client.post(url, json=body)
        response.raise_for_status()
        data = response.json()

        message = data["choices"][0]["message"]
        # reasoning_content へはフォールバックしない: 思考が打ち切られた応答では
        # そこに CoT の途中経過しか残っておらず、埋め込みに流すと検索意図を壊す。
        content = message.get("content") or ""

        # <think>...</think> ブロックを除去 (Qwen3 系等の思考モード対応)。
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return cleaned or None
