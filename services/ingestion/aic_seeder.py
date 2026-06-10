"""AICSeeder: Art Institute of Chicago の Public Domain 画像を Firebase Storage に投入する。

The Met より新しめ(印象派〜近代)でカラフルな作品を補うためのソース。AIC API は
キー不要で、検索応答に image_id と color(彩度 s)が含まれるため、Met と違い個別の
詳細取得は不要。彩度フィルタで褪色した茶色作品を除外できる。

  python -m services.ingestion.aic_seeder

os.environ から読むノブ:
  SEED_LIMIT             投入上限枚数 (既定 200)
  AIC_SEED_PREFIX        投入先 prefix (既定 aic-seed/)
  AIC_QUERIES            検索クエリ (カンマ区切り。未指定で多様な既定セット)
  AIC_MIN_SATURATION     color.s の下限 0-100 (既定 50。カラフル度)
  AIC_MIN_DATE           date_start の下限 (既定 1860)
  AIC_FILTER_PAINTINGS   絵画系 classification のみに絞る (既定 true)
  SEED_RANDOM_SEED       指定で再現可能、未指定なら毎回ランダム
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

_AIC_SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
_TIMEOUT_SECONDS = 60.0
_POLITE_SLEEP = 0.2
_PAGE_LIMIT = 100  # AIC search の 1 ページ最大

# AIC は AIC-User-Agent を推奨。通常の UA も付ける。
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "AIC-User-Agent": "image-search-seeder/1.0 (local verification)",
}

_RETRYABLE_STATUS = {403, 429, 500, 502, 503, 504}
_MAX_RETRIES = 4
_RETRY_BASE_SLEEP = 2.0
_RETRY_CAP_SECONDS = 120.0  # バックオフ上限 (CDN ブロックを待ち抜く)

_SEARCH_FIELDS = [
    "id",
    "title",
    "artist_display",
    "date_start",
    "date_end",
    "classification_title",
    "color",
    "image_id",
    "is_public_domain",
]

# 絵画系 classification 判定に使う部分文字列 (小文字)
_PAINTING_KEYWORDS = ("painting", "oil", "watercolor", "gouache", "tempera", "drawing")

# カラフル/近代に寄せた多様な主題クエリ
_DEFAULT_QUERIES = [
    "landscape",
    "portrait",
    "flowers",
    "still life",
    "woman",
    "city",
    "garden",
    "dancer",
    "music",
    "cafe",
    "boats",
    "river",
    "sea",
    "bridge",
    "park",
    "children",
    "harbor",
    "sunset",
    "mountains",
    "fruit",
    "interior",
    "horse",
    "street",
    "abstract",
]

_CANDIDATE_OVERSAMPLE = 4


class AICThrottledError(Exception):
    """AIC API のスロットリングが解消せず、リトライ上限に達した。"""


class AICClient:
    """Art Institute of Chicago API クライアント。"""

    def __init__(
        self,
        sleep: float = _POLITE_SLEEP,
        max_retries: int = _MAX_RETRIES,
        base_sleep: float = _RETRY_BASE_SLEEP,
    ) -> None:
        self._http_client = httpx.Client(timeout=_TIMEOUT_SECONDS, headers=_HEADERS)
        self._iiif_url = "https://www.artic.edu/iiif/2"  # 応答 config で上書き
        self._sleep = sleep
        self._max_retries = max_retries
        self._base_sleep = base_sleep

    def close(self) -> None:
        self._http_client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def iiif_url(self) -> str:
        return self._iiif_url

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """403/429/5xx を指数バックオフでリトライする。"""
        for attempt in range(self._max_retries + 1):
            resp = self._http_client.request(method, url, **kwargs)
            if resp.status_code in _RETRYABLE_STATUS:
                if attempt == self._max_retries:
                    raise AICThrottledError(
                        f"HTTP {resp.status_code} after {attempt} retries: {url}"
                    )
                retry_after = resp.headers.get("Retry-After", "")
                delay = (
                    float(retry_after)
                    if retry_after.isdigit()
                    else min(self._base_sleep * (2**attempt), _RETRY_CAP_SECONDS)
                )
                logger.warning(
                    "AIC throttled (HTTP %d), backoff %.1fs (attempt %d/%d)",
                    resp.status_code,
                    delay,
                    attempt + 1,
                    self._max_retries,
                    extra={
                        "event": "aic_seed.throttled",
                        "status_code": resp.status_code,
                        "delay": delay,
                        "attempt": attempt + 1,
                    },
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        raise AICThrottledError(f"exhausted retries: {url}")  # 到達しない保険

    def search(self, query: str, min_date: int, pages: int = 1) -> list[dict[str, Any]]:
        """Public Domain・画像あり・指定年以降の作品を検索する (最大 pages ページ)。"""
        out: list[dict[str, Any]] = []
        for page in range(1, pages + 1):
            body = {
                "q": query,
                "query": {
                    "bool": {
                        "must": [
                            {"term": {"is_public_domain": True}},
                            {"exists": {"field": "image_id"}},
                            {"range": {"date_start": {"gte": min_date}}},
                        ]
                    }
                },
                "fields": _SEARCH_FIELDS,
                "limit": _PAGE_LIMIT,
                "page": page,
            }
            resp = self._request("POST", _AIC_SEARCH_URL, json=body)
            data = resp.json()
            iiif = (data.get("config") or {}).get("iiif_url")
            if iiif:
                self._iiif_url = iiif
            recs = data.get("data") or []
            if not recs:
                break
            out.extend(recs)
            total_pages = (data.get("pagination") or {}).get("total_pages")
            if total_pages and page >= total_pages:
                break
            time.sleep(self._sleep)
        return out

    def image_url(self, image_id: str) -> str:
        """IIIF 画像 URL を生成する (長辺 843px)。"""
        return f"{self._iiif_url}/{image_id}/full/843,/0/default.jpg"

    def download_image(self, url: str) -> bytes:
        resp = self._request("GET", url)
        return resp.content


class AICSeeder:
    """AIC API → Firebase Storage への画像シード処理。"""

    def __init__(self) -> None:
        settings = Settings()
        configure_logging(settings)

        self._limit = int(os.environ.get("SEED_LIMIT", "200"))
        self._prefix = os.environ.get("AIC_SEED_PREFIX", "aic-seed/")
        queries_env = os.environ.get("AIC_QUERIES", "")
        self._queries = (
            [q.strip() for q in queries_env.split(",") if q.strip()]
            if queries_env
            else list(_DEFAULT_QUERIES)
        )
        self._min_saturation = int(os.environ.get("AIC_MIN_SATURATION", "50"))
        self._min_date = int(os.environ.get("AIC_MIN_DATE", "1860"))
        self._pages = max(1, int(os.environ.get("AIC_PAGES", "1")))
        self._sleep = float(os.environ.get("AIC_SLEEP", "0.2"))
        # 辛抱強ハーベスト: throttle 時に長めバックオフ + 多リトライし、
        # それでもダメなら全体中断せず該当アイテムをスキップして継続する。
        self._max_retries = int(os.environ.get("AIC_MAX_RETRIES", "4"))
        self._retry_base = float(os.environ.get("AIC_RETRY_BASE", "2.0"))
        self._abort_on_throttle = (
            os.environ.get("AIC_ABORT_ON_THROTTLE", "true").lower() == "true"
        )
        self._filter_paintings = (
            os.environ.get("AIC_FILTER_PAINTINGS", "true").lower() == "true"
        )
        seed_env = os.environ.get("SEED_RANDOM_SEED", "")
        self._rng = random.Random(int(seed_env)) if seed_env.strip() else random.Random()

        self._firebase = FirebaseStorageClient(
            credentials_path=settings.firebase_credentials_path,
            bucket_name=settings.firebase_storage_bucket,
        )

    def _eligible(self, rec: dict[str, Any]) -> bool:
        """カラフル & 絵画系 & 画像ありの作品か判定する。"""
        if not rec.get("is_public_domain") or not rec.get("image_id"):
            return False
        color = rec.get("color") or {}
        saturation = color.get("s")
        if saturation is None or saturation < self._min_saturation:
            return False
        if self._filter_paintings:
            classification = (rec.get("classification_title") or "").strip().lower()
            if not any(k in classification for k in _PAINTING_KEYWORDS):
                return False
        return True

    def execute(self) -> dict[str, Any]:
        """シード処理を実行し、サマリーを返す。"""
        seen_ids: set[int] = set()
        records: dict[int, dict[str, Any]] = {}
        uploaded = 0
        skipped_existing = 0
        skipped_ineligible = 0
        errors = 0
        aborted = False

        logger.info(
            "AIC seed start: limit=%d prefix=%s min_sat=%d min_date=%d",
            self._limit,
            self._prefix,
            self._min_saturation,
            self._min_date,
            extra={
                "event": "aic_seed.start",
                "limit": self._limit,
                "prefix": self._prefix,
                "min_saturation": self._min_saturation,
                "min_date": self._min_date,
            },
        )

        with AICClient(
            sleep=self._sleep,
            max_retries=self._max_retries,
            base_sleep=self._retry_base,
        ) as aic:
            # --- フェーズ1: クエリごとに検索 → 適格レコードをシャッフルしてサンプリング ---
            per_query_cap = max(
                1, math.ceil(self._limit * _CANDIDATE_OVERSAMPLE / len(self._queries))
            )
            candidate_ids: list[int] = []
            for query in self._queries:
                try:
                    results = aic.search(query, self._min_date, pages=self._pages)
                except AICThrottledError as e:
                    if self._abort_on_throttle:
                        aborted = True
                        logger.error(
                            "Aborting: AIC throttling unresolved during search: %s",
                            e,
                            extra={"event": "aic_seed.abort", "stage": "search"},
                        )
                        break
                    # patient モード: このクエリはスキップして次へ
                    logger.warning(
                        "Search throttled, skipping query %s: %s",
                        query,
                        e,
                        extra={"event": "aic_seed.search_throttle_skip", "query": query},
                    )
                    continue
                except httpx.HTTPError as e:
                    logger.warning(
                        "AIC search failed for %s: %s",
                        query,
                        e,
                        extra={
                            "event": "aic_seed.search_error",
                            "query": query,
                            "error": str(e),
                        },
                    )
                    continue

                eligible = [r for r in results if self._eligible(r)]
                self._rng.shuffle(eligible)
                sampled = eligible[:per_query_cap]
                for r in sampled:
                    records.setdefault(r["id"], r)
                    candidate_ids.append(r["id"])
                logger.info(
                    "AIC search: query=%s results=%d eligible=%d sampled=%d",
                    query,
                    len(results),
                    len(eligible),
                    len(sampled),
                    extra={
                        "event": "aic_seed.search",
                        "query": query,
                        "results": len(results),
                        "eligible": len(eligible),
                        "sampled": len(sampled),
                    },
                )

            # 重複排除 + 全体シャッフル
            candidate_ids = list(dict.fromkeys(candidate_ids))
            self._rng.shuffle(candidate_ids)

            # --- フェーズ2: ダウンロード & アップロード ---
            for aic_id in candidate_ids:
                if aborted or uploaded >= self._limit:
                    break
                if aic_id in seen_ids:
                    continue
                seen_ids.add(aic_id)
                rec = records[aic_id]
                blob_path = f"{self._prefix}aic-{aic_id}.jpg"

                if self._firebase.blob_exists(blob_path):
                    skipped_existing += 1
                    logger.info(
                        "Skip existing: %s",
                        blob_path,
                        extra={
                            "event": "aic_seed.skip_existing",
                            "aic_id": aic_id,
                            "blob_path": blob_path,
                        },
                    )
                    continue

                time.sleep(self._sleep)
                url = aic.image_url(rec["image_id"])
                try:
                    content = aic.download_image(url)
                    self._firebase.upload_image(blob_path, content, "image/jpeg")
                except AICThrottledError as e:
                    if self._abort_on_throttle:
                        aborted = True
                        logger.error(
                            "Aborting: AIC throttling unresolved during download: %s",
                            e,
                            extra={"event": "aic_seed.abort", "stage": "download"},
                        )
                        break
                    # patient モード: この1枚はスキップして次へ
                    errors += 1
                    logger.warning(
                        "Download throttled, skipping %d: %s",
                        aic_id,
                        e,
                        extra={"event": "aic_seed.download_throttle_skip", "aic_id": aic_id},
                    )
                    continue
                except Exception as e:  # noqa: BLE001 - 1件失敗で全体を止めない
                    errors += 1
                    logger.warning(
                        "Download/upload failed for %d: %s",
                        aic_id,
                        e,
                        extra={
                            "event": "aic_seed.upload_error",
                            "aic_id": aic_id,
                            "error": str(e),
                        },
                    )
                    continue

                uploaded += 1
                logger.info(
                    "Uploaded [%d/%d]: %s (sat=%s)",
                    uploaded,
                    self._limit,
                    blob_path,
                    (rec.get("color") or {}).get("s"),
                    extra={
                        "event": "aic_seed.uploaded",
                        "aic_id": aic_id,
                        "blob_path": blob_path,
                        "uploaded": uploaded,
                        "title": rec.get("title"),
                    },
                )

            if not aborted and uploaded < self._limit:
                logger.warning(
                    "Candidate pool exhausted before limit: uploaded=%d < limit=%d "
                    "(AIC_QUERIES を増やすか AIC_MIN_SATURATION を下げる)",
                    uploaded,
                    self._limit,
                    extra={
                        "event": "aic_seed.pool_exhausted",
                        "uploaded": uploaded,
                        "limit": self._limit,
                    },
                )

        summary = {
            "uploaded": uploaded,
            "skipped_existing": skipped_existing,
            "skipped_ineligible": skipped_ineligible,
            "errors": errors,
            "unique_candidates": len(candidate_ids),
            "aborted": aborted,
        }
        logger.info(
            "AIC seed finish: %s",
            summary,
            extra={"event": "aic_seed.finish", **summary},
        )
        return summary


def main() -> None:
    seeder = AICSeeder()
    summary = seeder.execute()
    logger.info("AIC seed summary: %s", summary)


if __name__ == "__main__":
    main()
