#!/usr/bin/env python3
"""評価対象コレクション全作品の日本語キャプションを VLM 画像再抽出で生成する。

Qdrant (artworks_current) を読み取り専用 scroll し、payload の image_url から
画像を取得して LM Studio で日本語キャプションを生成する。json_schema は使わない
素のテキスト生成 (thinking と json_schema の干渉回避、research.md 参照)。

本番インデックスへの書き込みは一切行わない。出力は評価用データファイルのみ。

実行 (リポジトリルートから、Qdrant / LM Studio 稼働済みであること):
    .venv/bin/python scripts/build_japanese_captions.py [--limit N] [--force]

再実行時は生成済み artwork_id をスキップし、失敗分・未処理分のみ生成する。
--force で全件再生成。出力: config/eval_captions_ja.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.clients.vlm import _detect_mime_type  # noqa: E402
from shared.config import Settings  # noqa: E402

OUTPUT_PATH = REPO_ROOT / "config" / "eval_captions_ja.json"

PROMPT_VERSION = "v1"

# 日本語キャプション専用プロンプト (タグ抽出なし・JSON なし)。
# インデックス済み英語キャプションと同じ文体 (1-2 文の視覚的描写 + キーワード) に
# 揃え、(B) Ruri 構成の評価対象を Phase 2 本実装の生成物に近づける。
CAPTION_PROMPT = """\
この作品画像を見て、日本語のキャプションを書いてください。

形式:
- 1〜2文の簡潔な視覚的描写 (何が描かれているか、雰囲気、色調)
- 続けて主要な視覚的キーワードを数個、読点区切りで添える

ルール:
- 出力はキャプション本文のみ。説明・前置き・引用符は不要
- 画像から読み取れない内容は書かない

/no_think"""

_VLM_TIMEOUT_S = 120.0
_IMAGE_TIMEOUT_S = 30.0
_MAX_TOKENS = 512


class CaptionGenerationError(Exception):
    """日本語キャプション生成に失敗した場合の例外。"""


def select_pending(
    all_ids: list[str],
    captions: dict[str, str],
    failures: list[str],
    *,
    force: bool,
) -> list[str]:
    """生成対象の artwork_id を返す。

    通常は生成済み (captions に存在) をスキップし、失敗分・未処理分のみ。
    force=True で全件。入力順を保つ。
    """
    if force:
        return list(all_ids)
    return [aid for aid in all_ids if aid not in captions]


def parse_caption_response(data: dict) -> str:
    """LM Studio 応答からキャプション本文を抽出する。

    content のみ使用し reasoning_content にはフォールバックしない
    (思考の途中経過が混入するため)。空応答は失敗扱い。
    """
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise CaptionGenerationError(f"unexpected response structure: {e}") from e

    content = message.get("content") or ""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not cleaned:
        raise CaptionGenerationError("empty caption response")
    return cleaned


def load_checkpoint(path: Path) -> tuple[dict[str, str], list[str]]:
    """既存出力ファイルから (captions, failures) を読み込む。なければ空。"""
    if not path.exists():
        return {}, []
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("captions", {})), list(data.get("failures", []))


def run_batch(
    artworks: list[tuple[str, str]],
    *,
    fetch_image: Callable[[str], bytes],
    generate_caption: Callable[[bytes], str],
    out_path: Path,
    collection: str,
    vlm_model: str,
    force: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """キャプション生成バッチを実行し、1 件ごとにチェックポイント保存する。"""
    captions, failures = ({}, []) if force else load_checkpoint(out_path)
    image_urls = dict(artworks)
    all_ids = [aid for aid, _ in artworks]

    pending = select_pending(all_ids, captions, failures, force=force)
    if limit is not None:
        pending = pending[:limit]
    skipped = len(all_ids) - len(pending) if limit is None else 0

    def save() -> None:
        out_path.write_text(
            json.dumps(
                {
                    "_meta": {
                        "generated_at": datetime.now().isoformat(timespec="seconds"),
                        "vlm_model": vlm_model,
                        "prompt_version": PROMPT_VERSION,
                        "collection": collection,
                    },
                    "captions": captions,
                    "failures": failures,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    generated = 0
    pending_set = set(pending)
    for i, aid in enumerate(pending, start=1):
        try:
            image_bytes = fetch_image(image_urls[aid])
            caption = generate_caption(image_bytes)
        except Exception as e:
            print(f"[{i}/{len(pending)}] {aid} FAILED: {e}")
            if aid not in failures:
                failures.append(aid)
            save()
            continue

        captions[aid] = caption
        failures = [f for f in failures if f != aid]
        generated += 1
        print(f"[{i}/{len(pending)}] {aid} ok: {caption[:60]}")
        save()

    save()
    return {
        "generated": generated,
        "skipped": skipped,
        "failed": len([f for f in failures if f in pending_set]),
    }


def check_services(qdrant_url: str, lm_studio_url: str, alias: str) -> None:
    """前提サービスの稼働を確認する。不可なら必要サービスを明示してエラー終了。"""
    missing: list[str] = []
    try:
        r = httpx.get(f"{qdrant_url}/collections/{alias}", timeout=5.0)
        r.raise_for_status()
    except Exception as e:
        missing.append(f"Qdrant ({qdrant_url}, collection={alias}): {e}")
    try:
        r = httpx.get(f"{lm_studio_url}/v1/models", timeout=5.0)
        r.raise_for_status()
    except Exception as e:
        missing.append(f"LM Studio ({lm_studio_url}): {e}")
    if missing:
        print("必要なサービスに接続できません:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        sys.exit(1)


def scroll_artworks(qdrant_url: str, alias: str) -> list[tuple[str, str]]:
    """エイリアス経由で全作品の (artwork_id, image_url) を読み取り専用 scroll で取得する。"""
    artworks: list[tuple[str, str]] = []
    offset = None
    with httpx.Client(timeout=30.0) as client:
        while True:
            body: dict = {
                "limit": 100,
                "with_payload": ["artwork_id", "image_url"],
            }
            if offset is not None:
                body["offset"] = offset
            r = client.post(f"{qdrant_url}/collections/{alias}/points/scroll", json=body)
            r.raise_for_status()
            result = r.json()["result"]
            for p in result["points"]:
                pl = p["payload"]
                artworks.append((pl["artwork_id"], pl["image_url"]))
            offset = result.get("next_page_offset")
            if offset is None:
                break
    return sorted(artworks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="生成する最大件数 (スモーク用)")
    ap.add_argument("--force", action="store_true", help="生成済みも含めて全件再生成する")
    args = ap.parse_args()

    settings = Settings()
    qdrant_url = f"http://{settings.qdrant_host}:{settings.qdrant_port}"
    check_services(qdrant_url, settings.lm_studio_url, settings.qdrant_alias)

    artworks = scroll_artworks(qdrant_url, settings.qdrant_alias)
    print(f"対象作品: {len(artworks)} 件 (collection={settings.qdrant_alias})")

    http_client = httpx.Client(timeout=_VLM_TIMEOUT_S)

    def fetch_image(url: str) -> bytes:
        r = httpx.get(url, timeout=_IMAGE_TIMEOUT_S)
        r.raise_for_status()
        return r.content

    def generate_caption(image_bytes: bytes) -> str:
        import base64

        mime = _detect_mime_type(image_bytes)
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        body: dict = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": CAPTION_PROMPT},
                    ],
                }
            ],
            "temperature": 0.2,
            "max_tokens": _MAX_TOKENS,
        }
        if settings.lm_studio_model:
            body["model"] = settings.lm_studio_model
        r = http_client.post(f"{settings.lm_studio_url}/v1/chat/completions", json=body)
        r.raise_for_status()
        return parse_caption_response(r.json())

    try:
        result = run_batch(
            artworks,
            fetch_image=fetch_image,
            generate_caption=generate_caption,
            out_path=OUTPUT_PATH,
            collection=settings.qdrant_alias,
            vlm_model=settings.lm_studio_model or "(lm studio default)",
            force=args.force,
            limit=args.limit,
        )
    finally:
        http_client.close()

    print(
        f"\n完了: generated={result['generated']} skipped={result['skipped']} "
        f"failed={result['failed']}"
    )
    print(f"saved: {OUTPUT_PATH}")
    if result["failed"]:
        print("失敗分は再実行で再生成されます。")
        sys.exit(2)


if __name__ == "__main__":
    main()
