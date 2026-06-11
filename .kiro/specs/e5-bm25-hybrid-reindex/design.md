# Technical Design: e5-bm25-hybrid-reindex

## Overview

**Purpose**: オフライン比較 (`caption-embedding-offline-eval`) で確定した採用構成を本番検索経路に適用する。`text_semantic` を multilingual-e5-large (1024 次元) に置き換え、BM25 sparse (英語キャプション + 英語正規化タグ) を追加し、検索 API を 3 系統 RRF 融合に拡張する。

**Users**: 検索ユーザーは雰囲気クエリ (tag_miss) でも具体語クエリでも関連性の高い結果を得る。運用担当者は Blue/Green 再インデックスでゼロダウンタイム移行とロールバックを行う。

**Impact**: Qdrant コレクションスキーマ (named vector 次元変更 + sparse 追加)、埋め込みサービス (e5 同居)、インジェスションパイプライン、検索 API (3 系統融合)、再インデックス CLI (migrate モード) を変更する。評価ゲートは E2E tag_miss nDCG@10 > 0.284。

### Goals
- `text_semantic` = e5 (1024 次元、`passage: `/`query: ` プレフィックス) の生成・検索経路を確立する
- BM25 sparse チャネル (`bm25` named sparse vector、IDF はサーバ側 modifier) を追加する
- 旧コレクションからの決定論的な migrate (payload・image_semantic はコピー) で Blue/Green 移行する
- E2E ゲート (tag_miss nDCG@10 > 0.284 かつ tag_hit 悪化なし) を通過し記録する

### Non-Goals
- 該当なし判定・スコア閾値 (Phase 3)
- VLM リランカー (保留)、VLM プロンプト変更・日本語キャプション (Ruri 不採用により消滅)
- クエリ書き換えコンポーネント自体の変更 (位置づけ再評価は E2E 計測の解釈として行う)
- catchup のスキーマ変換対応 (移行中はインジェスト凍結で回避)

## Architecture

### Existing Architecture Analysis
- 検索: parse → rewrite (失敗時劣化) → SigLIP2 `embed_text` 1 本 → `search_multi` (2 系統共用) → `fuse_rrf` → 0 件フォールバック → リランカー (`services/search/app.py:156-233`)
- `search_multi` は単一 dense ベクトルを全系統で共用する前提 (`shared/qdrant/repository.py:179-218`) — 本件で崩れるため契約変更が必要
- 再インデックス: orchestrator (create → populate → ValidationGate → alias swap) は populate をコールバック注入する設計で、migrate モードの追加に開いている
- 維持すべき既存パターン: アプリ側 RRF (`fuse_rrf` は N 系統対応済み)、タグ prefilter + 0 件フォールバック、リランカーのスコア合成、`_meta` 付き結果 JSON、Settings による設定外部化

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph SearchOnline [検索 オンライン]
        App[search app] --> QP[QueryParser]
        App --> QR[QueryRewriter LM Studio]
        App --> EC[EmbeddingClient]
        App --> BM[Bm25Encoder shared]
        App --> Repo[QdrantRepository search_multi]
        Repo --> Fuse[fuse_rrf]
        Fuse --> RR[Reranker]
    end
    subgraph EmbedSvc [embedding service port 8100]
        EC --> SigEnc[SigLIP2 encoder]
        EC --> E5Enc[e5 encoder]
    end
    subgraph Offline [インジェスト 再インデックス オフライン]
        Pipe[IngestionPipeline] --> EC2[EmbeddingClient]
        Pipe --> BM2[Bm25Encoder shared]
        Mig[ReindexMigrator scroll変換] --> EC2
        Mig --> BM2
        EC2 --> SigEnc
        EC2 --> E5Enc
    end
    Repo --> Q[(Qdrant artworks_current)]
    Pipe --> Q
    Mig -. 旧collection scroll .-> Q
    Mig --> QNew[(新collection)]
```

**Architecture Integration**:
- Selected pattern: 全コンポーネント拡張 (research.md の Option A)。新サービスは作らず、e5 は既存埋め込みサービスに同居、BM25 は `shared/` の軽量エンコーダとして両プロセスに組み込み
- Domain boundaries: 埋め込み推論 (torch 依存) はサービスに隔離、sparse 化 (onnx 軽量) は共有モジュール、融合・劣化制御は search app、移行は ingestion 側 CLI
- New components rationale: `Bm25Encoder` (sparse は本リポジトリ初)、`ReindexMigrator` (キャプション非決定性を避ける scroll 変換、research.md 参照)
- Steering compliance: オフライン/オンライン分離 (クエリ 1 文の埋め込みのみオンライン)、設定外部化、共有は `/shared/` 経由

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| テキスト埋め込み | sentence-transformers (`intfloat/multilingual-e5-large`) | text_semantic の生成 (1024 次元) | `embedding` extra に追加。MPS 動作実績あり (オフライン評価) |
| sparse 生成 | fastembed (`Qdrant/bm25`) **新規依存** | BM25 sparse の文書/クエリ埋め込み | onnxruntime ベースで torch 不要。本体 dependencies に追加 |
| ベクトル DB | Qdrant (named vectors + sparse) | `bm25` sparse は `SparseVectorParams(modifier=IDF)` | IDF はサーバ側計算 (research.md) |
| 検索 API / 埋め込みサービス | FastAPI (既存) | 3 系統融合 / e5 エンドポイント追加 | 変更のみ、新サービスなし |

## System Flows

検索フロー (3 系統融合、劣化分岐つき):

```mermaid
flowchart TB
    Q[日本語クエリ] --> Parse[QueryParser でフィルタ抽出]
    Parse --> RW{書き換え成功?}
    RW -- yes --> EQ[埋め込み用クエリ = 書き換え英語]
    RW -- no --> EQraw[埋め込み用クエリ = 元クエリ]
    EQ --> Branches[系統別クエリ表現を構築]
    EQraw --> Branches
    Branches --> T[text_semantic e5 query埋め込み クエリソースは設定 既定raw]
    Branches --> I[image_semantic SigLIP2 text埋め込み]
    Branches --> B{書き換え成功?}
    B -- yes --> BM[bm25 英語クエリのsparse化]
    B -- no --> Skip[bm25系統を除外]
    T --> Multi[search_multi 1RPC バッチ + prefilter]
    I --> Multi
    BM --> Multi
    Multi --> RRF[fuse_rrf]
    RRF --> FB{フィルタありで0件?}
    FB -- yes --> Retry[フィルタなしで再検索]
    FB -- no --> Rerank[リランカー]
    Retry --> Rerank
    Rerank --> Res[応答 match_reasons付き]
```

- 系統別クエリ表現: e5 (text_semantic 用) と SigLIP2 (image_semantic 用) は別の埋め込み呼び出し。いずれかの埋め込み呼び出しが失敗した系統は除外し、残る系統で継続する (全滅時のみ 5xx)
- **text_semantic のクエリソースは設定 `text_branch_query_source` (raw | rewritten) で選択し、既定は raw (元の日本語クエリ)**。オフライン比較で e5 は raw 0.497 > rewritten 0.480 (tag_miss nDCG@10) であり、採用根拠の最良値を本番経路が再現することを優先する。E2E 計測で両設定を比較して確定する (Req 5.2)
- image_semantic は Phase 1 どおり書き換え英語 (成功時) を使用。bm25 のクエリは**書き換え後英語クエリのみ** (Req 2.2)。書き換え失敗時は bm25 を除外 (日本語クエリは英語 Snowball トークナイズと不整合のため、元クエリ実行より除外が正しい劣化)
- **検索モード**: `search_mode` 設定 (`legacy` | `hybrid`) で旧経路 (SigLIP2 ベクトル共用 2 系統、現行挙動) と新経路 (上記 3 系統) を切り替える。エイリアス切替とモード変更を対で行う (Migration Strategy 参照)

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1, 1.2 | 文書側 e5 埋め込み + passage プレフィックス | EmbeddingService (e5), IngestionPipeline, ReindexMigrator | `POST /embed/text/e5` (kind=passage) | 移行フロー |
| 1.3 | クエリ側 e5 埋め込み | EmbeddingService (e5), SearchApp | `POST /embed/text/e5` (kind=query) | 検索フロー |
| 1.4 | ローカル推論 | EmbeddingService | localhost のみ | — |
| 1.5 | 構成の外部化 | Settings | `text_embedding_*` 設定群 | — |
| 1.6 | 新規インジェストの構成一致 | IngestionPipeline → 同一エンドポイント | プレフィックスはサービス側付与 | — |
| 2.1 | BM25 文書側生成 | Bm25Encoder, IngestionPipeline, ReindexMigrator | `embed_doc(caption, tags)` | 移行フロー |
| 2.2 | 書き換え英語クエリで BM25 検索 | SearchApp, Bm25Encoder | `embed_query(text)` | 検索フロー |
| 2.3 | 書き換え失敗時の劣化 | SearchApp | 系統除外ロジック | 検索フロー (Skip 分岐) |
| 2.4 | BM25 構成の外部化 | Settings | `bm25_*` 設定群 | — |
| 3.1, 3.2 | Blue/Green 構築と稼働継続 | ReindexOrchestrator (既存) + ReindexMigrator | migrate モード CLI | 移行フロー |
| 3.3 | ValidationGate 通過時のみ切替 | ValidationGate (既存), BuildReindexSamples | `scripts/build_reindex_samples.py` | 移行フロー |
| 3.4 | 即時ロールバック | AliasAdmin (既存), Settings (`search_mode`) | rollback + フラグ戻し | 移行フロー |
| 3.5 | image_semantic 不変 | ReindexMigrator | 旧コレクションからベクトルコピー | 移行フロー |
| 4.1 | 3 系統 RRF 融合 | QdrantRepository.search_multi, fuse_rrf | 系統名→クエリ表現 dict | 検索フロー |
| 4.2 | prefilter / 0 件フォールバック維持 | SearchApp (既存挙動) | 変更なし | 検索フロー (FB 分岐) |
| 4.3 | 系統障害時の劣化継続 | SearchApp | 系統除外ロジック | 検索フロー |
| 4.4 | リランカー適用 + 重み設定化 | Reranker, Settings | `rerank_w_*` 設定群 | — |
| 4.5 | p95 < 2s | SearchApp | E2E 計測で確認 | — |
| 4.6 | ヒット理由表示維持 | Reranker (既存) | `match_reasons` 不変 | — |
| 5.1–5.5 | E2E 計測・ゲート判定・記録 | eval_search.py (既存) + 比較記録 | `docs/eval-results/` | — |

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|--------------|--------|--------------|------------------|-----------|
| EmbeddingService (e5 追加) | services/embedding | SigLIP2 + e5 の 2 エンコーダ提供 | 1.1–1.4, 1.6 | sentence-transformers (P0) | API |
| EmbeddingClient (拡張) | shared/clients | e5 エンドポイント呼び出し追加 | 1.3, 1.6 | EmbeddingService (P0) | Service |
| Bm25Encoder | shared (新規) | 文書/クエリの BM25 sparse 化 | 2.1, 2.2, 2.4 | fastembed (P0) | Service |
| QdrantRepository (拡張) | shared/qdrant | スキーマ拡張 + 多表現 search_multi | 1.1, 2.1, 4.1 | qdrant-client (P0) | Service |
| SearchApp (拡張) | services/search | 系統別クエリ構築・劣化制御・融合 | 2.2, 2.3, 4.1–4.6 | 上記全部 (P0) | API |
| IngestionPipeline (拡張) | services/ingestion | 新規作品の e5 + bm25 生成 | 1.1, 1.6, 2.1 | EmbeddingClient, Bm25Encoder (P0) | Batch |
| ReindexMigrator | services/ingestion (新規) | 旧→新コレクションの scroll 変換 | 3.1, 3.5, 1.1, 2.1 | QdrantRepository, EmbeddingClient, Bm25Encoder (P0) | Batch |
| BuildReindexSamples | scripts (新規) | ValidationGate サンプルの新スキーマ用再生成 | 3.3 | EmbeddingClient (e5), Bm25Encoder (P0) | Batch |
| Settings (拡張) | shared/config | 新設定群 + 検索モードフラグ | 1.5, 2.4, 3.4, 4.4 | — | State |

### services/embedding

#### EmbeddingService (e5 エンコーダ追加)

| Field | Detail |
|-------|--------|
| Intent | SigLIP2 (画像/テキスト) と e5 (テキスト専用) を単一サービスで提供 |
| Requirements | 1.1, 1.2, 1.3, 1.4, 1.6 |

**Responsibilities & Constraints**
- lifespan で両エンコーダをロード (SigLIP2 ~3GB + e5 ~2.2GB、MPS 優先・CPU フォールバック)
- e5 エンドポイントは `kind` に応じて Settings のプレフィックス (`query: ` / `passage: `) を**サービス側で付与**してから埋め込む。呼び出し側はプレフィックスを知らない (構成一致の契約化、Req 1.6)
- 既存 `/embed/image`, `/embed/text` (SigLIP2) は無変更 (image_semantic 経路の互換維持)

**Contracts**: API [x]

##### API Contract
| Method | Endpoint | Request | Response | Errors |
|--------|----------|---------|----------|--------|
| POST | /embed/text/e5 | `{"text": str, "kind": "query"\|"passage"}` | `{"vector": float[1024], "model": str}` | 400 (kind 不正), 503 (モデル未ロード) |

### shared

#### EmbeddingClient (拡張)

| Field | Detail |
|-------|--------|
| Intent | e5 エンドポイント呼び出しメソッドの追加 |
| Requirements | 1.3, 1.6 |

**Contracts**: Service [x]

##### Service Interface
```python
class EmbeddingClient:
    def embed_text(self, text: str) -> list[float]: ...          # 既存 (SigLIP2, 1152)
    def embed_text_e5(self, text: str, kind: Literal["query", "passage"]) -> list[float]:
        """e5 埋め込み (1024)。次元は settings.text_vector_dim で検証する。"""
```
- Preconditions: 埋め込みサービス稼働。Postconditions: 次元検証済みベクトル。失敗時 `EmbeddingError` (呼び出し側が系統除外を判断)

#### Bm25Encoder (`shared/sparse/bm25.py` 新規)

| Field | Detail |
|-------|--------|
| Intent | fastembed `Qdrant/bm25` による文書/クエリの sparse 化 (ステートレス) |
| Requirements | 2.1, 2.2, 2.4 |

**Responsibilities & Constraints**
- 文書側: キャプションと正規化タグ群をスペース結合したテキストを `embed`。クエリ側: 書き換え後英語クエリを `query_embed`
- IDF はコレクション側 modifier に委譲 (エンコーダはコーパス状態を持たない)
- モデル ID は Settings (`bm25_model_id`) から注入

**Contracts**: Service [x]

##### Service Interface
```python
@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]

class Bm25Encoder:
    def embed_doc(self, caption: str, tags: list[str]) -> SparseVector: ...
    def embed_query(self, text: str) -> SparseVector: ...
```
- Invariants: 同一入力→同一出力 (決定論)。空テキストは空 sparse (検索時は系統除外で扱う)

#### QdrantRepository (拡張)

| Field | Detail |
|-------|--------|
| Intent | per-vector 次元のスキーマ作成と多表現バッチ検索 |
| Requirements | 1.1, 2.1, 4.1 |

**Responsibilities & Constraints**
- `ensure_collection`: `image_semantic` (1152)・`text_semantic` (`settings.text_vector_dim`=1024)・sparse `bm25` (`SparseVectorParams(modifier=IDF)`) を定義。payload index は既存どおり
- `search_multi`: 「系統名 → クエリ表現 (dense list[float] | SparseVector)」の dict を受け、1 RPC (`query_batch_points`) で実行。フィルタは全系統に同一適用 (既存挙動)
- `upsert_artwork`: `bm25` sparse を追加で受け取る

**Contracts**: Service [x]

##### Service Interface
```python
BranchQuery = list[float] | SparseVector

class QdrantRepository:
    def search_multi(
        self,
        queries: dict[str, BranchQuery],   # 系統名 -> クエリ表現 (渡された系統のみ検索)
        filters: SearchFilters | None,
        limit: int,
    ) -> list[list[SearchResult]]: ...
    def upsert_artwork(
        self, artwork_id: str, image_vector: list[float], text_vector: list[float],
        bm25_vector: SparseVector, payload: ArtworkPayload,
        collection: str | None = None,
    ) -> None: ...
```
- Preconditions: queries は空でない。Postconditions: 戻り値の系統順は queries の挿入順と一致 (fuse_rrf へそのまま渡せる)

### services/search

#### SearchApp (拡張)

| Field | Detail |
|-------|--------|
| Intent | 系統別クエリ表現の構築・系統劣化制御・3 系統融合 |
| Requirements | 2.2, 2.3, 4.1, 4.2, 4.3, 4.5, 4.6 |

**Responsibilities & Constraints**
- モード分岐: `search_mode == "legacy"` では現行経路 (SigLIP2 ベクトル共用 2 系統) を完全維持、`"hybrid"` では 3 系統構築。両経路を同一バイナリに共存させ、設定のみで切替・ロールバックできる (Req 3.4)
- 系統構築 (hybrid): text_semantic = `embed_text_e5(text_branch_query_source に応じた raw|書き換えクエリ, kind="query")` / image_semantic = `embed_text(書き換え成功時は英語、失敗時は元クエリ)` (SigLIP2、既存) / bm25 = 書き換え成功時のみ `embed_query(書き換え英語)`
- 劣化制御: 系統単位の失敗 (EmbeddingError 等) はログして除外し、残る系統で検索。全系統失敗時のみ 5xx (Req 4.3)
- prefilter・0 件フォールバック・`fuse_rrf`・リランカー・`match_reasons` は既存挙動を維持 (フォールバック再検索も同じ系統 dict で実行)
- リランカー重み定数は Settings 化 (`rerank_w_vector` 等、既定値は現行定数と同値) (Req 4.4)

**Contracts**: API [x] — 検索 API の外部契約 (`POST /api/artworks/search` のリクエスト/レスポンス) は不変

### services/ingestion

#### IngestionPipeline (拡張)

| Field | Detail |
|-------|--------|
| Intent | 新規作品に e5 text_semantic + bm25 を生成 (Req 1.6 の構成一致) |
| Requirements | 1.1, 1.6, 2.1 |

**Contracts**: Batch [x] — `embed_text` 呼び出しを `embed_text_e5(caption, kind="passage")` に置き換え、`Bm25Encoder.embed_doc(caption, normalized_tags)` を追加。他の段 (VLM・色抽出・taxonomy) は不変

#### ReindexMigrator (新規)

| Field | Detail |
|-------|--------|
| Intent | 旧コレクションを scroll し、新スキーマへ決定論的に変換投入する populate 実装 |
| Requirements | 3.1, 3.5, 1.1, 1.2, 2.1 |

**Responsibilities & Constraints**
- 旧コレクションから (payload, image_semantic ベクトル) を with_vectors 付き scroll で取得
- payload と image_semantic は**そのままコピー** (Req 3.5)。text_semantic は payload.caption から e5 (passage)、bm25 は caption + タグから生成
- VLM・LM Studio・Firebase に依存しない (キャプション非決定性の回避、research.md 参照)
- 既存 ReindexOrchestrator の populate コールバックとして実行 (create → migrate → ValidationGate → swap のフローは既存どおり)

**Contracts**: Batch [x]

##### Batch / Job Contract
- Trigger: reindex CLI の migrate モード (例: `python -m services.ingestion.reindex_cli --mode migrate --source <旧物理名>`)。dry-run 対応 (既存 CLI と同様)
- Input / validation: 旧コレクションの存在と件数、埋め込みサービス稼働を起動時チェック
- Output / destination: 新物理コレクション (例: `artworks_aic_v2`)
- Idempotency & recovery: point_id は既存と同じ決定論的 ID (`sha256(artwork_id)`) のため再実行で重複しない。途中失敗は再実行で上書き

### shared/config

#### Settings (拡張) — 新設定群 (Req 1.5, 2.4, 4.4)

```python
# テキスト埋め込み (text_semantic)
text_embedding_model_id: str = "intfloat/multilingual-e5-large"
text_vector_dim: int = 1024
text_query_prefix: str = "query: "
text_doc_prefix: str = "passage: "
# BM25 sparse
bm25_model_id: str = "Qdrant/bm25"
# 検索モード (legacy: 現行 2 系統 / hybrid: 3 系統)。ロールバック手段を兼ねる
search_mode: Literal["legacy", "hybrid"] = "legacy"
# text_semantic 系統のクエリソース (オフライン比較で raw が最良のため既定 raw)
text_branch_query_source: Literal["raw", "rewritten"] = "raw"
# リランカー重み (既定値は現行定数と同値)
rerank_w_vector: float = 0.65
rerank_w_motif: float = 0.15
rerank_w_color: float = 0.10
rerank_w_brightness: float = 0.05
rerank_w_freeform: float = 0.05
```
- 既存 `vector_dim: int = 1152` は image_semantic (SigLIP2) 専用となる (名称変更はせず docstring で役割を明確化し、変更波及を抑える)

## Data Models

### Physical Data Model (Qdrant 新コレクション)

| Vector 名 | 型 | 次元/設定 | 生成元 |
|---|---|---|---|
| `image_semantic` | dense COSINE | 1152 (SigLIP2、不変) | 旧コレクションからコピー (migrate) / SigLIP2 (新規インジェスト) |
| `text_semantic` | dense COSINE | **1024 (e5)** | `passage: ` + caption の e5 埋め込み |
| `bm25` | **sparse, modifier=IDF** | 可変長 | caption + 正規化タグの fastembed BM25 |

- payload・payload index は完全不変 (caption / 各タグ / スコア類 / image_url 等)
- point_id 体系も不変 (`sha256(artwork_id)`)

### Data Contracts & Integration
- 検索 API の外部契約 (`SearchRequest` / `SearchResponse` / `match_reasons`) は不変 (Req 4.6)
- `config/reindex_samples.json` は `scripts/build_reindex_samples.py` で新スキーマ用に再生成する: text_semantic サンプルは e5 1024 次元、加えて bm25 サンプル (sparse) を任意追加。ValidationGate のサンプルクエリが新コレクションで実行可能であることが切替の前提 (Req 3.3)

## Error Handling

### Error Strategy
オンライン検索は「系統単位の劣化継続」、オフライン移行は「即時失敗 + 再実行」(冪等) を基本とする。

### Error Categories and Responses
- **書き換え失敗** (オンライン): bm25 系統を除外し dense 2 系統で継続。既存の警告ログ (`query_rewrite`) を踏襲 (Req 2.3)
- **埋め込みサービス障害** (オンライン): 失敗した系統のみ除外 (e5 失敗 → image_semantic + bm25 / SigLIP2 失敗 → text_semantic + bm25)。全系統失敗時のみ 5xx (Req 4.3)。系統除外はログに `event: branch_skipped` で記録
- **migrate 中の障害** (オフライン): バッチ失敗は即時エラー終了 → 再実行 (冪等)。旧コレクションは無変更のため本番影響なし
- **ValidationGate 不通過**: エイリアスを切り替えず終了 (既存挙動)。サンプル次元不一致は設定ミスとして明確なエラーメッセージを出す
- **ゲート不通過 (E2E)**: `AliasAdmin.rollback` で旧コレクションへ戻し原因分析 (Req 5.3)

### Monitoring
既存の構造化ログに系統除外イベントと使用系統リストを追加。E2E 計測の `_meta` に対象コレクション・系統構成を記録する。

## Testing Strategy

### Unit Tests (モデル推論・Qdrant はモック)
1. `ensure_collection`: per-vector 次元 + sparse (modifier=IDF) のスキーマ生成
2. `search_multi`: 系統 dict (dense/sparse 混在) → バッチリクエスト変換、系統順序保証
3. SearchApp 劣化制御: 書き換え失敗→bm25 除外 / e5 失敗→残 2 系統 / 全滅→5xx
4. `Bm25Encoder`: 文書 (caption+タグ) とクエリの決定論的 sparse 化、空入力
5. ReindexMigrator: payload・image_semantic のコピー不変性、text_semantic/bm25 の新規生成 (モック)
6. EmbeddingService: `/embed/text/e5` の kind 別プレフィックス付与・次元・エラー

### Integration Tests
1. migrate dry-run → ValidationGate → swap の一連 (テスト用コレクション)
2. 検索 E2E: 3 系統融合 + prefilter + 0 件フォールバック + リランカー (実 Qdrant)
3. 新規インジェスト 1 件が新スキーマで検索可能になること (Req 1.6)

### Performance
- E2E 評価 (`scripts/eval_search.py`) と同時にレイテンシ計測 (p95 < 2s、Req 4.5)
- 埋め込みサービスのウォームアップ後メモリと e5 クエリ埋め込み時間を記録

## Migration Strategy

```mermaid
flowchart TB
    Dep[依存追加 settings スキーマ拡張] --> Svc[embedding service に e5 追加]
    Svc --> Code[pipeline repository search の拡張]
    Code --> Samples[reindex_samples を新スキーマ用に再生成]
    Samples --> Freeze[インジェスト凍結を宣言]
    Freeze --> Mig[migrate モードで新コレクション構築]
    Mig --> Gate1{ValidationGate}
    Gate1 -- pass --> Swap[エイリアス切替]
    Gate1 -- fail --> Fix[原因修正し再実行]
    Swap --> Eval[E2E 計測 eval_search]
    Eval --> Gate2{tag_miss nDCG10 が 0.284 超 かつ tag_hit 悪化なし}
    Gate2 -- pass --> Done[完了 記録 凍結解除]
    Gate2 -- fail --> RB[rollback で旧コレクションへ]
    RB --> Analyze[原因分析]
```

- **切替機構は `search_mode` 設定フラグで確定**: 新コードは `legacy` 既定でデプロイし旧コレクションで従来挙動を継続 → エイリアス切替と同時に `search_mode=hybrid` に変更して検索サービスを再起動。**ロールバック = `AliasAdmin.rollback` + `search_mode=legacy` + 再起動** (Req 3.4)。両経路が同一バイナリに共存するため、コード再デプロイなしで往復できる
- ValidationGate サンプルの再生成は `scripts/build_reindex_samples.py` (BuildReindexSamples) が担う (Req 3.3 の前提条件)
- インジェスト凍結は migrate 開始〜切替完了まで。catchup は本移行では使用しない (runbook に注記)

## Supporting References
- 計測根拠・採用判定: [docs/eval-results/caption-embedding-summary.md](../../../docs/eval-results/caption-embedding-summary.md)
- 論点比較 (推論経路 / BM25 / search_multi / catchup): [gap-analysis.md](gap-analysis.md)
- 調査ログと決定記録: [research.md](research.md)
