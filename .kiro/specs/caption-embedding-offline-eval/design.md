# Technical Design: caption-embedding-offline-eval

## Overview

**Purpose**: 検索品質改善 Phase 2 の入口として、キャプション照合用埋め込みモデルの候補 ((A) multilingual-e5-large / (A') BGE-M3 × 英語キャプション、(B) Ruri v3 × 日本語キャプション) をオフラインで定量比較し、再インデックスで採用するモデル構成を確定する。

**Users**: 検索品質改善の担当者が、評価スクリプトをホスト環境 (`.venv`) から実行し、比較レポートに基づいて Phase 2 本実装の採否判断を行う。

**Impact**: 本番系 (Qdrant コレクション・検索 API・インジェスション) には一切変更を加えない。成果物は評価スクリプト群・評価用データファイル・計測結果・比較レポートのみ。

### Goals
- 候補 3 構成 + 現行 SigLIP2 ベースラインを、同一プロトコル (単系統・融合なし) で公平に比較する
- (B) 案の前提となる日本語キャプション 380 件を Phase 2 本実装と同じ経路 (VLM 画像再抽出) で生成する
- tag_miss nDCG@10 を主指標とする採用ゲート判定を比較レポートとして記録する

### Non-Goals
- 本番インデックスの変更・再インデックス (Phase 2 本実装のスコープ)
- BM25/sparse ベクトルの評価 (Phase 2 本実装で追加)
- RRF 融合・リランカーを含めた E2E 検索品質の計測 (既存 `eval_search.py` の責務)
- VLM プロンプトの本番変更 (英日両キャプション生成への変更は Phase 2 本実装)

## Architecture

### Existing Architecture Analysis
- 評価基盤は `scripts/` 配下のホスト実行スクリプト (`eval_search.py` / `build_eval_set.py`) + `config/eval_queries.json` + `docs/eval-results/*.json` で構成済み
- `eval_search.py` は検索 API 経由の E2E 計測であり、単系統分離ができない (gap-analysis 参照)。本フィーチャーは**並列する新しい評価経路**を追加し、既存スクリプトは変更しない (指標関数の共有モジュール抽出のみ)
- 重い推論はオフラインに限定する steering 方針と整合 (評価はすべてオフラインバッチ)

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph DataPrep [事前データ準備 各1回]
        BJC[build_japanese_captions] --> CapJA[captions_ja JSON]
        BRQ[build_rewritten_queries] --> RWQ[rewritten_queries JSON]
        Qdrant[(Qdrant artworks_current)] -. scroll 読み取りのみ .-> BJC
        LMStudio[LM Studio] -.-> BJC
        LMStudio -.-> BRQ
    end
    subgraph EvalLoop [評価ループ 構成ごと]
        CFG[eval_embedding_configs JSON] --> EVAL[eval_caption_embedding]
        CapJA --> EVAL
        RWQ --> EVAL
        EvalSet[eval_queries JSON] --> EVAL
        Qdrant -. scroll 読み取りのみ .-> EVAL
        ST[sentence-transformers モデル] --> EVAL
        SigSvc[SigLIP2 embedding service] -. ベースライン構成のみ .-> EVAL
        EVAL --> Results[docs eval-results JSON]
    end
    Results --> Report[比較レポート Markdown]
    Metrics[eval_metrics 共有モジュール] --> EVAL
```

**Architecture Integration**:
- Selected pattern: 新規スクリプト群 + インメモリ・ブルートフォース評価 (gap-analysis Option B)。Qdrant は読み取り (scroll) のみで、書き込み経路が存在しないため本番無影響 (2.3, 3.4) が構造的に保証される
- Domain boundaries: データ準備 (LM Studio 依存) と評価ループ (埋め込みモデル依存) を別スクリプトに分離。評価ループは LM Studio が停止していても実行できる
- Existing patterns preserved: `scripts/` ホスト実行・`sys.path.insert` でのプロジェクト import・`docs/eval-results/<label>.json` 結果形式・`_meta` 付き JSON
- New components rationale: 単系統分離は既存経路 (検索 API) では実現不可能なため新規評価経路が必要 (gap-analysis 参照)
- Steering compliance: オフライン/オンライン分離、設定外部化、snake_case 命名

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| 評価スクリプト | Python 3.11+ (`.venv` ホスト実行) | データ準備・評価・採点 | 既存 `scripts/` パターン踏襲 |
| 埋め込み推論 | sentence-transformers>=3.0 (新規, `eval` extra) | e5 / BGE-M3 / Ruri v3 の dense 埋め込み | torch/transformers を同梱。MPS 優先・CPU フォールバック |
| 類似度計算 | numpy>=1.26 (新規, `eval` extra) | 正規化ベクトル行列積による全件コサイン類似度 | 380 件 × 34 クエリで全探索 |
| ベースライン埋め込み | 既存 SigLIP2 embedding service (HTTP) | 現行構成の同一プロトコル計測 | `shared/clients/embedding.py` 流用 |
| 日本語キャプション生成 | LM Studio (qwen3.5-35b-a3b) | VLM 画像再抽出 | json_schema 不使用の素テキスト生成 (research.md 参照) |
| クエリ書き換え | 既存 `services/search/query_rewriter.py` | 書き換えクエリの事前固定 | 評価ループからは切り離しファイル経由で参照 |

新規依存は `pyproject.toml` の optional-dependencies `eval` extra に隔離する (既存 `embedding` extra と同パターン)。

## System Flows

評価実行フロー (構成 × クエリセットのマトリクス):

```mermaid
flowchart TB
    Load[構成定義と評価セットをロード] --> Docs[対象コレクションをscrollしキャプション取得]
    Docs --> Lang{キャプション言語}
    Lang -- en --> EmbedEN[英語キャプションに文書プレフィックス付与し埋め込み]
    Lang -- ja --> EmbedJA[captions_ja に文書プレフィックス付与し埋め込み]
    EmbedEN --> QSet[クエリセット選択 raw または rewritten]
    EmbedJA --> QSet
    QSet --> EmbedQ[クエリにクエリプレフィックス付与し埋め込み]
    EmbedQ --> Rank[正規化ベクトル行列積で全件ランキング]
    Rank --> Score[既存指標関数で P R nDCG を採点]
    Score --> Agg[overall tag_hit tag_miss 集計]
    Agg --> Save[結果JSONを docs eval-results に保存]
```

- クエリセットのマトリクスは**キャプション言語に応じて非対称**とする: rewritten セット (Phase 1 の書き換えは日本語→英語キャプション風のため英語テキスト) は `caption_lang == "en"` の構成のみに適用し、(B) Ruri-ja 構成は raw (日本語クエリ) を主比較とする。クロスリンガルが弱い Ruri に英語書き換えクエリを入れると (B) だけ意味の異なる計測になり順位付け (4.1) を歪めるため
- 書き換えテキストは事前固定ファイルから読むため、適用される全構成が同一の書き換え結果を共有する (公平性、5.4)
- 全構成で文書集合 (artwork_id 集合) と正解集合を同一に保つ。日本語キャプションに生成失敗の欠損が残っている場合、(B) 構成の評価は即時エラーで中断する (公平性インバリアント)

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1 | 3 構成 (e5 / BGE-M3 / Ruri) の評価 | EvalConfig, EmbedderFactory | `eval_embedding_configs.json` | 評価実行フロー |
| 1.2 | プレフィックス付与 | EvalConfig, Embedder | `query_prefix` / `doc_prefix` フィールド | 同上 |
| 1.3 | 構成の外部化 | EvalConfig | `config/eval_embedding_configs.json` | — |
| 1.4 | SigLIP2 ベースライン併記 | SigLIPEmbedder (HTTP), 比較レポート | `shared/clients/embedding.py` | 同上 |
| 2.1 | 全作品の日本語キャプション生成 | JapaneseCaptionBuilder | `captions_ja.json` | データ準備 |
| 2.2 | 失敗記録と部分再実行 | JapaneseCaptionBuilder | チェックポイント (`failures` + 生成済みスキップ) | データ準備 |
| 2.3 | 本番インデックス非書き込み | JapaneseCaptionBuilder | Qdrant scroll (read-only) | — |
| 2.4 | 英語キャプション・ペイロード不変 | 同上 | 同上 | — |
| 2.5 | ローカル推論 | JapaneseCaptionBuilder | LM Studio (localhost) | — |
| 3.1 | P/R/nDCG@k 計測 | EvalMetrics (抽出), EvalRunner | `eval_metrics.py` | 評価実行フロー |
| 3.2 | グループ別集計 | EvalMetrics, EvalRunner | `aggregate()` | 同上 |
| 3.3 | 単系統 (融合なし) 計測 | EvalRunner (ブルートフォース) | numpy 行列積 | 同上 |
| 3.4 | 本番無影響 | EvalRunner | Qdrant scroll (read-only) | — |
| 3.5 | ローカル埋め込み推論 | EmbedderFactory | sentence-transformers / SigLIP2 service | — |
| 3.6 | 書き換えクエリ併用 | RewrittenQueryBuilder, EvalRunner | `rewritten_queries.json` + `--query-set` | データ準備 + 評価フロー |
| 4.1 | tag_miss nDCG@10 で順位付け | 比較レポート | レポート構成 | — |
| 4.2 | 副指標と悪化有無の明示 | 比較レポート | 同上 | — |
| 4.3 | 採用ゲート (全候補が現行未満なら停止) | 比較レポート, 運用ルール | 同上 | — |
| 4.4 | 判定根拠の記録 | 比較レポート | 同上 | — |
| 5.1 | 結果 JSON 保存 | EvalRunner | `docs/eval-results/<label>.json` | 評価フロー |
| 5.2 | 評価条件の記録 | EvalRunner | 結果 JSON `_meta` 拡張 | 同上 |
| 5.3 | 比較サマリ Markdown | 比較レポート | `docs/eval-results/caption-embedding-summary.md` | — |
| 5.4 | 再現性 (同一正解集合・固定書き換え) | EvalRunner, RewrittenQueryBuilder | 既存 `eval_queries.json` + 固定ファイル | — |

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|--------------|--------|--------------|------------------|-----------|
| EvalMetrics | scripts 共有 | 指標関数の共有モジュール化 | 3.1, 3.2 | なし (純関数) | Service |
| JapaneseCaptionBuilder | scripts/データ準備 | 日本語キャプション全件生成 | 2.1–2.5 | Qdrant (P0), LM Studio (P0), payload image_url (P0) | Batch |
| RewrittenQueryBuilder | scripts/データ準備 | 書き換えクエリの事前固定 | 3.6, 5.4 | QueryRewriter (P0), LM Studio (P0) | Batch |
| EvalRunner + EmbedderFactory | scripts/評価 | 構成マトリクスの単系統評価 | 1.1–1.4, 3.1–3.6, 5.1, 5.2 | sentence-transformers (P0), Qdrant scroll (P0), SigLIP2 service (P1: ベースライン時のみ) | Batch, Service |
| 比較レポート | docs | ゲート判定と採用根拠の記録 | 4.1–4.4, 5.3 | 結果 JSON (P0) | — |

### scripts 共有

#### EvalMetrics (`scripts/eval_metrics.py`)

| Field | Detail |
|-------|--------|
| Intent | `eval_search.py` から指標関数を抽出し両評価経路で共有 |
| Requirements | 3.1, 3.2 |

**Responsibilities & Constraints**
- `precision_at_k` / `recall_at_k` (capped) / `ndcg_at_k` / `aggregate` の純関数のみを持つ。I/O なし
- 既存 `eval_search.py` はこのモジュールを import するよう変更する (数値挙動は不変、回帰テストで担保)

**Contracts**: Service [x]

##### Service Interface
```python
def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float: ...
def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float: ...
def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float: ...
def aggregate(rows: list[dict]) -> dict[str, float]: ...
```
- Preconditions: `ranked` はランキング順の artwork_id、`k >= 1`
- Postconditions: 戻り値は [0, 1]。既存実装と同一の数値を返す (移動のみ、ロジック変更禁止)

### scripts/データ準備

#### JapaneseCaptionBuilder (`scripts/build_japanese_captions.py`)

| Field | Detail |
|-------|--------|
| Intent | 評価対象コレクション全作品の日本語キャプションを VLM 画像再抽出で生成 |
| Requirements | 2.1, 2.2, 2.3, 2.4, 2.5 |

**Responsibilities & Constraints**
- Qdrant `artworks_current` を scroll し (artwork_id, image_url) を取得 → payload の `image_url` から画像取得 → LM Studio で日本語キャプション生成 → JSON 保存。AIC 固有の URL 再構築には依存しない (他ソース作品が混在しても動作する)
- **読み取り専用**: Qdrant への書き込み API を一切呼ばない (2.3, 2.4)
- json_schema を使わない素のテキスト生成。プロンプトは日本語キャプション専用 (タグ抽出なし)。`content` が空の場合は失敗として記録 (research.md の Decision 参照)

**Dependencies**
- Outbound: Qdrant REST scroll — 作品一覧 (artwork_id, image_url) 取得 (P0)
- Outbound: LM Studio `/v1/chat/completions` — キャプション生成 (P0)
- Outbound: payload `image_url` の画像ホスト — 画像取得 (P0)
- External: `shared/clients/vlm.py` — 画像メッセージ構築パターンの参考 (プロンプト構造が異なるため流用は部分的)

**Contracts**: Batch [x]

##### Batch / Job Contract
- Trigger: 手動実行 `.venv/bin/python scripts/build_japanese_captions.py [--limit N] [--force]`
- Input / validation: Qdrant・LM Studio の稼働を起動時にチェックし、不可なら必要サービスを明示してエラー終了
- Output / destination: `config/eval_captions_ja.json`
- Idempotency & recovery: 出力ファイルが既に存在する場合、生成済み artwork_id をスキップして失敗分・未処理分のみ生成する (2.2)。`--force` で全再生成

#### RewrittenQueryBuilder (`scripts/build_rewritten_queries.py`)

| Field | Detail |
|-------|--------|
| Intent | 評価セット 34 クエリの書き換え結果を 1 回だけ生成しファイルに固定 |
| Requirements | 3.6, 5.4 |

**Responsibilities & Constraints**
- `services/search/query_rewriter.py` の `QueryRewriter` を直接 import して全クエリを書き換え。書き換え失敗クエリは元クエリをそのまま記録し `fallback: true` を付す (本番のフォールバック挙動と一致)

**Contracts**: Batch [x]

##### Batch / Job Contract
- Trigger: 手動実行 (LM Studio 稼働が前提)
- Output / destination: `config/eval_rewritten_queries.json`
- Idempotency & recovery: 全件一括再生成 (34 件・数十秒のため部分再開は不要)

### scripts/評価

#### EvalRunner + EmbedderFactory (`scripts/eval_caption_embedding.py`)

| Field | Detail |
|-------|--------|
| Intent | 構成 × クエリセットのマトリクスで単系統ブルートフォース評価を実行 |
| Requirements | 1.1, 1.2, 1.3, 1.4, 3.1–3.6, 5.1, 5.2 |

**Responsibilities & Constraints**
- 構成定義 (`config/eval_embedding_configs.json`) を読み、構成ごとに: 文書埋め込み → クエリ埋め込み → 行列積ランキング → 採点 → 結果保存
- Embedder は backend 種別で生成: `sentence_transformers` (e5/BGE-M3/Ruri) / `siglip2_service` (ベースライン、HTTP)
- 全ベクトルを L2 正規化してから行列積 (= コサイン類似度)。Qdrant への検索クエリ・書き込みは行わない (3.3, 3.4)
- デバイスは MPS 優先・利用不可時は CPU フォールバック (3.5)。使用デバイスを `_meta` に記録
- 文書埋め込みは構成ごとに 1 回だけ計算し、raw / rewritten クエリセット間で再利用する

**Dependencies**
- Outbound: Qdrant REST scroll — 英語キャプション・タグ取得 (P0)
- Outbound: SigLIP2 embedding service — ベースライン構成のみ (P1)
- External: sentence-transformers>=3.0 — 候補モデル推論 (P0)。初回実行時に HuggingFace からモデルダウンロード

**Contracts**: Batch [x] / Service [x]

##### Service Interface
```python
@dataclass(frozen=True)
class EvalConfig:
    config_id: str          # 例: "e5-large-en", "bge-m3-en", "ruri-v3-ja", "siglip2-en-baseline"
    backend: str            # "sentence_transformers" | "siglip2_service"
    model_id: str           # HF モデル ID または "siglip2"
    caption_lang: str       # "en" | "ja"
    query_prefix: str       # 例: "query: ", "検索クエリ: ", ""
    doc_prefix: str         # 例: "passage: ", "検索文書: ", ""

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> "np.ndarray":
        """shape (n, dim) の埋め込みを返す。正規化は呼び出し側で行う。"""
```
- Preconditions: `caption_lang == "ja"` の構成は `eval_captions_ja.json` が全作品分存在すること (欠損があれば即時エラー)
- Postconditions: 構成 × クエリセットごとに `docs/eval-results/<label>.json` を出力
- Invariants: 全構成で文書集合 (artwork_id 集合) と正解集合が同一

##### Batch / Job Contract
- Trigger: `.venv/bin/python scripts/eval_caption_embedding.py --label <label> [--configs id1,id2] [--query-set raw|rewritten|both] [--k 10]`
- Idempotency & recovery: 同一ラベルは上書き。モデルロード・埋め込み失敗は構成単位でエラー報告し、他構成の計測は継続する

### docs

#### 比較レポート (`docs/eval-results/caption-embedding-summary.md`)

| Field | Detail |
|-------|--------|
| Intent | 構成間の順位付け・ゲート判定・採用根拠を記録する手動作成ドキュメント |
| Requirements | 4.1, 4.2, 4.3, 4.4, 5.3 |

**Responsibilities & Constraints**
- 主指標 tag_miss nDCG@10 で構成を順位付けし (4.1)、副指標 (tag_hit / overall) と現行構成からの悪化有無を併記する (4.2)
- ゲート判定 (4.3) は同一プロトコル内 (単系統ブルートフォース) の SigLIP2 ベースラインとの比較で行う
- **ゲートの弁別力補強**: 単系統 SigLIP2 ベースラインは低水準 (phase0.5 の純ベクトル値 tag_miss nDCG@10 ≈ 0.1 前後) が予想され、全候補が容易に通過しうる。このため Phase 1 E2E 値 (tag_miss nDCG@10 = 0.284、書き換え + RRF 融合込み) を**参考値**として併記し、計測プロトコルが異なる旨を明記した上で「再インデックスに見合う改善幅か」の判断材料とする (4.4)
- 採用判定・根拠・次のアクション (Phase 2 本実装へ進む / 原因分析) を記録する

## Data Models

### Data Contracts & Integration

**構成定義 `config/eval_embedding_configs.json`** (1.3):
```json
{
  "configs": [
    {"config_id": "siglip2-en-baseline", "backend": "siglip2_service", "model_id": "siglip2", "caption_lang": "en", "query_prefix": "", "doc_prefix": ""},
    {"config_id": "e5-large-en", "backend": "sentence_transformers", "model_id": "intfloat/multilingual-e5-large", "caption_lang": "en", "query_prefix": "query: ", "doc_prefix": "passage: "},
    {"config_id": "bge-m3-en", "backend": "sentence_transformers", "model_id": "BAAI/bge-m3", "caption_lang": "en", "query_prefix": "", "doc_prefix": ""},
    {"config_id": "ruri-v3-ja", "backend": "sentence_transformers", "model_id": "cl-nagoya/ruri-v3-310m", "caption_lang": "ja", "query_prefix": "検索クエリ: ", "doc_prefix": "検索文書: "}
  ]
}
```

**日本語キャプション `config/eval_captions_ja.json`** (2.1, 2.2):
```json
{
  "_meta": {"generated_at": "<ISO8601>", "vlm_model": "<model id>", "prompt_version": "v1", "collection": "artworks_current"},
  "captions": {"<artwork_id>": "<日本語キャプション>"},
  "failures": ["<artwork_id>"]
}
```

**書き換えクエリ `config/eval_rewritten_queries.json`** (3.6, 5.4):
```json
{
  "_meta": {"generated_at": "<ISO8601>", "rewrite_model": "<model id>"},
  "queries": {"<query_id>": {"original": "<原文>", "rewritten": "<書き換え後>", "fallback": false}}
}
```

**結果 JSON `docs/eval-results/<label>.json`** (5.1, 5.2): 既存 `eval_search.py` 形式 (`_meta` + `summary` + `per_query`) を踏襲し、`_meta` に `config_id` / `model_id` / `caption_lang` / `query_prefix` / `doc_prefix` / `query_set` / `collection` / `device` を追加する。

## Error Handling

### Error Strategy
評価スクリプトは「途中で黙って劣化する」より「即時に明確に失敗する」を優先する (計測値の信頼性が成果物のため)。

### Error Categories and Responses
- **前提サービス停止** (Qdrant / LM Studio / SigLIP2 service): 起動時ヘルスチェックで検出し、どのサービスが必要かを明示してエラー終了
- **VLM キャプション生成失敗** (空応答・タイムアウト): 該当 artwork_id を `failures` に記録して継続。終了時に失敗件数を報告し、再実行で失敗分のみ再生成 (2.2)
- **日本語キャプション欠損のまま (B) 構成を評価**: 即時エラー (公平性インバリアント違反のため継続しない)
- **モデルロード失敗** (ダウンロード失敗・メモリ不足): 構成単位でエラー報告し他構成は継続。MPS 初期化失敗は CPU フォールバックし、使用デバイスをログと `_meta` に記録

### Monitoring
標準出力に進捗 (n/380 等) と最終サマリ (Markdown テーブル、既存 `eval_search.py` と同形式) を出力。結果 JSON の `_meta` に実行条件を残し事後検証可能にする (5.2)。

## Testing Strategy

### Unit Tests (pytest, モデル推論はモック)
1. `eval_metrics.py`: 既存 `eval_search.py` 内関数との数値一致 (移動リファクタの回帰ガード)
2. プレフィックス付与: 構成の `query_prefix` / `doc_prefix` が埋め込み入力に正しく前置される
3. ランキング計算: 正解が既知の合成ベクトル小行列で行列積ランキングの正しさを検証
4. チェックポイント再開: 生成済み ID のスキップ・失敗分の再生成・`--force` の全再生成
5. 日本語キャプション欠損時の即時エラー (公平性インバリアント)

### Integration Tests (実モデル・手動スモーク)
1. 3 候補モデルの 1 文埋め込みスモーク (MPS/CPU 動作、次元数確認) — 実装の最初のタスクで実施 (research.md のリスク対応)
2. ベースライン構成 (SigLIP2 service 経由) の 1 クエリ E2E 実行
3. 書き換えファイル生成 → 評価ハーネスでの読み込みの一連動作

### 検証ステップ (テスト外)
- 日本語キャプション 10 件程度の目視サンプル確認 (品質ゲート、research.md の Follow-up)

## Performance & Scalability
- 計測規模は 380 文書 × 34 クエリ × 4 構成 × 2 クエリセット。埋め込み回数は文書 380 × 4 構成 + クエリ 68 × 4 構成程度で、MPS なら数分・CPU でも許容範囲
- 日本語キャプション生成 (VLM 380 件) が最長工程 (約 30-60 分見込み)。チェックポイントにより分割実行・中断再開が可能
