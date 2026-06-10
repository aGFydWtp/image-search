"""MetSeeder: The Met Museum API のパブリックドメイン画像を Firebase Storage に投入する。

スタンドアロンの運用スクリプト。ingestion バッチ (services.ingestion.run) が後から読み込む
blob を作る。画像のみをアップロードし、artwork_id はファイル名の stem (met-{objectID}) になる。

  python -m services.ingestion.met_seeder

seeder 固有のノブは os.environ から読み込む (Settings には足さない):
  SEED_LIMIT             投入上限枚数 (既定 500)
  SEED_PREFIX            投入先 prefix (既定 met-seed/)
  SEED_QUERIES           検索クエリ (カンマ区切り。未指定時は既定セット)
  SEED_FILTER_PAINTINGS  絵画系 classification のみに絞る (既定 true)
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from typing import Any, Self

import httpx

from shared.config import Settings
from shared.logging import configure_logging

from services.ingestion.firebase_storage import FirebaseStorageClient

logger = logging.getLogger(__name__)

_MET_BASE = "https://collectionapi.metmuseum.org/public/collection/v1"
_TIMEOUT_SECONDS = 60.0
_POLITE_SLEEP = 0.25  # ~4 req/sec。連続バーストでの 403 スロットリングを緩和する

# Met API はデフォルトの httpx UA (python-httpx/*) を 403 でブロックするため、
# ブラウザ風 User-Agent を明示する。
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# Akamai のボット保護がバーストを 403/429 で遮断するため、指数バックオフでリトライする。
_RETRYABLE_STATUS = {403, 429, 500, 502, 503, 504}
_MAX_RETRIES = 4
_RETRY_BASE_SLEEP = 2.0  # backoff: 2, 4, 8, 16 秒


class MetThrottledError(Exception):
    """Met API のスロットリングが解消せず、リトライ上限に達した。"""


# 絵画系 classification フィルタ (小文字で比較)
_PAINTING_CLASSIFICATIONS = {"paintings", "drawings", "prints", "watercolors"}

# 多様性確保のためのデフォルトクエリ。山水画偏重を避け、人物・動物・静物・都市・
# 宗教画・神話など主題を広くばらけさせる。
_DEFAULT_QUERIES = [
    "portrait",
    "woman",
    "child",
    "flowers",
    "still life",
    "fruit",
    "animal",
    "horse",
    "bird",
    "dog",
    "ship",
    "city",
    "garden",
    "dance",
    "music",
    "river",
    "mountain",
    "snow",
    "night",
    "religious",
    "mythology",
    "war",
    "king",
    "market",
    "landscape",
    "seascape",
    "abstract",
]

# クエリごとに limit*oversample/クエリ数 件を候補化し、ineligible/重複の脱落を吸収する。
_CANDIDATE_OVERSAMPLE = 4


class MetClient:
    """The Met Collection API クライアント (VLMClient のスタイルに準拠)。"""

    def __init__(self) -> None:
        self._http_client = httpx.Client(
            timeout=_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT}
        )

    def close(self) -> None:
        """HTTPクライアントをクローズする。"""
        self._http_client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        """GET し、403/429/5xx は指数バックオフでリトライする。

        リトライ上限に達したら MetThrottledError を送出する (呼び出し側で全体を中断)。
        """
        for attempt in range(_MAX_RETRIES + 1):
            resp = self._http_client.get(url, params=params)
            if resp.status_code in _RETRYABLE_STATUS:
                if attempt == _MAX_RETRIES:
                    raise MetThrottledError(
                        f"HTTP {resp.status_code} after {attempt} retries: {url}"
                    )
                retry_after = resp.headers.get("Retry-After", "")
                delay = (
                    float(retry_after)
                    if retry_after.isdigit()
                    else _RETRY_BASE_SLEEP * (2**attempt)
                )
                logger.warning(
                    "Met throttled (HTTP %d), backoff %.1fs (attempt %d/%d)",
                    resp.status_code,
                    delay,
                    attempt + 1,
                    _MAX_RETRIES,
                    extra={
                        "event": "met_seed.throttled",
                        "status_code": resp.status_code,
                        "delay": delay,
                        "attempt": attempt + 1,
                    },
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        raise MetThrottledError(f"exhausted retries: {url}")  # 到達しない保険

    def search_object_ids(self, query: str) -> list[int]:
        """画像ありのオブジェクトIDを検索する。"""
        resp = self._get(f"{_MET_BASE}/search", params={"hasImages": "true", "q": query})
        data = resp.json()
        return data.get("objectIDs") or []

    def get_object(self, object_id: int) -> dict[str, Any]:
        """オブジェクト詳細を取得する。"""
        resp = self._get(f"{_MET_BASE}/objects/{object_id}")
        return resp.json()

    def download_image(self, image_url: str) -> bytes:
        """画像バイナリをダウンロードする。"""
        resp = self._get(image_url)
        return resp.content


class MetSeeder:
    """Met API → Firebase Storage への画像シード処理。"""

    def __init__(self) -> None:
        settings = Settings()
        configure_logging(settings)

        self._limit = int(os.environ.get("SEED_LIMIT", "500"))
        self._prefix = os.environ.get("SEED_PREFIX", "met-seed/")
        queries_env = os.environ.get("SEED_QUERIES", "")
        self._queries = (
            [q.strip() for q in queries_env.split(",") if q.strip()]
            if queries_env
            else list(_DEFAULT_QUERIES)
        )
        self._filter_paintings = (
            os.environ.get("SEED_FILTER_PAINTINGS", "true").lower() == "true"
        )
        # SEED_RANDOM_SEED を指定すると再現可能。未指定なら毎回ランダム。
        seed_env = os.environ.get("SEED_RANDOM_SEED", "")
        self._rng = random.Random(int(seed_env)) if seed_env.strip() else random.Random()

        self._firebase = FirebaseStorageClient(
            credentials_path=settings.firebase_credentials_path,
            bucket_name=settings.firebase_storage_bucket,
        )

    def _eligible_image_url(self, obj: dict[str, Any]) -> str | None:
        """投入対象なら画像URLを返す。対象外なら None。"""
        if not obj.get("isPublicDomain"):
            return None
        image_url = obj.get("primaryImageSmall") or obj.get("primaryImage")
        if not image_url:
            return None
        if self._filter_paintings:
            classification = (obj.get("classification") or "").strip().lower()
            if classification not in _PAINTING_CLASSIFICATIONS:
                return None
        return image_url

    def execute(self) -> dict[str, Any]:
        """シード処理を実行し、サマリーを返す。"""
        seen_ids: set[int] = set()
        uploaded = 0
        skipped_existing = 0
        skipped_ineligible = 0
        errors = 0

        logger.info(
            "Met seed start: limit=%d prefix=%s",
            self._limit,
            self._prefix,
            extra={
                "event": "met_seed.start",
                "limit": self._limit,
                "prefix": self._prefix,
                "queries": self._queries,
                "filter_paintings": self._filter_paintings,
            },
        )

        aborted = False
        with MetClient() as met:
            # --- フェーズ1: 各クエリの結果をシャッフルして均等にサンプリング ---
            # Met 検索は固定の関連度順を返すため、上位 N 件をそのまま採ると主題が偏る。
            # クエリごとにシャッフルして per_query_cap 件を採り、全体も混ぜる。
            per_query_cap = max(
                1, math.ceil(self._limit * _CANDIDATE_OVERSAMPLE / len(self._queries))
            )
            candidate_ids: list[int] = []
            for query in self._queries:
                try:
                    object_ids = met.search_object_ids(query)
                except MetThrottledError as e:
                    aborted = True
                    logger.error(
                        "Aborting: Met throttling unresolved during search: %s",
                        e,
                        extra={"event": "met_seed.abort", "stage": "search"},
                    )
                    break
                except httpx.HTTPError as e:
                    logger.warning(
                        "Met search failed for %s: %s",
                        query,
                        e,
                        extra={
                            "event": "met_seed.search_error",
                            "query": query,
                            "error": str(e),
                        },
                    )
                    continue

                self._rng.shuffle(object_ids)
                sampled = object_ids[:per_query_cap]
                candidate_ids.extend(sampled)
                logger.info(
                    "Met search results: query=%s total=%d sampled=%d",
                    query,
                    len(object_ids),
                    len(sampled),
                    extra={
                        "event": "met_seed.search",
                        "query": query,
                        "count": len(object_ids),
                        "sampled": len(sampled),
                    },
                )

            # 重複排除 + 全体シャッフル (クエリ間もランダムに混ぜる)
            candidate_ids = list(dict.fromkeys(candidate_ids))
            self._rng.shuffle(candidate_ids)

            # --- フェーズ2: 候補を順に取得・アップロード ---
            for object_id in candidate_ids:
                if aborted or uploaded >= self._limit:
                    break
                if object_id in seen_ids:
                    continue
                seen_ids.add(object_id)
                time.sleep(_POLITE_SLEEP)

                try:
                    obj = met.get_object(object_id)
                except MetThrottledError as e:
                    aborted = True
                    logger.error(
                        "Aborting: Met throttling unresolved during object fetch: %s",
                        e,
                        extra={"event": "met_seed.abort", "stage": "object"},
                    )
                    break
                except httpx.HTTPError as e:
                    errors += 1
                    logger.warning(
                        "Met object fetch failed for %d: %s",
                        object_id,
                        e,
                        extra={
                            "event": "met_seed.object_error",
                            "object_id": object_id,
                            "error": str(e),
                        },
                    )
                    continue

                image_url = self._eligible_image_url(obj)
                if image_url is None:
                    skipped_ineligible += 1
                    continue

                blob_path = f"{self._prefix}met-{object_id}.jpg"

                # 冪等性: 既存ならスキップ
                if self._firebase.blob_exists(blob_path):
                    skipped_existing += 1
                    logger.info(
                        "Skip existing: %s",
                        blob_path,
                        extra={
                            "event": "met_seed.skip_existing",
                            "object_id": object_id,
                            "blob_path": blob_path,
                        },
                    )
                    continue

                try:
                    content = met.download_image(image_url)
                    self._firebase.upload_image(blob_path, content, "image/jpeg")
                except MetThrottledError as e:
                    aborted = True
                    logger.error(
                        "Aborting: Met throttling unresolved during download: %s",
                        e,
                        extra={"event": "met_seed.abort", "stage": "download"},
                    )
                    break
                except Exception as e:  # noqa: BLE001 - 1件失敗で全体を止めない
                    errors += 1
                    logger.warning(
                        "Upload failed for %d: %s",
                        object_id,
                        e,
                        extra={
                            "event": "met_seed.upload_error",
                            "object_id": object_id,
                            "error": str(e),
                        },
                    )
                    continue

                uploaded += 1
                logger.info(
                    "Uploaded [%d/%d]: %s",
                    uploaded,
                    self._limit,
                    blob_path,
                    extra={
                        "event": "met_seed.uploaded",
                        "object_id": object_id,
                        "blob_path": blob_path,
                        "uploaded": uploaded,
                        "title": obj.get("title"),
                    },
                )

            # サイレントな打ち切りを避ける: 候補が尽きて limit に届かなかった場合は明示
            if not aborted and uploaded < self._limit:
                logger.warning(
                    "Candidate pool exhausted before limit: uploaded=%d < limit=%d "
                    "(SEED_QUERIES を増やすか _CANDIDATE_OVERSAMPLE を上げる)",
                    uploaded,
                    self._limit,
                    extra={
                        "event": "met_seed.pool_exhausted",
                        "uploaded": uploaded,
                        "limit": self._limit,
                    },
                )

        summary = {
            "uploaded": uploaded,
            "skipped_existing": skipped_existing,
            "skipped_ineligible": skipped_ineligible,
            "errors": errors,
            "unique_objects_seen": len(seen_ids),
            "aborted": aborted,
        }
        logger.info(
            "Met seed finish: %s",
            summary,
            extra={"event": "met_seed.finish", **summary},
        )
        return summary


def main() -> None:
    seeder = MetSeeder()
    summary = seeder.execute()
    logger.info("Met seed summary: %s", summary)


if __name__ == "__main__":
    main()
