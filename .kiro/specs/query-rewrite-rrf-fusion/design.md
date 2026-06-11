# Technical Design: query-rewrite-rrf-fusion

## Overview

**Purpose**: タグフィルタがヒットしない自然言語クエリ (tag_miss) の検索品質を、再インデックスなしのオンライン検索パス改善で引き上げる。検索ユーザーは雰囲気・様式などタグ外の表現でも関連作品に到達できるようになる。

**Users**: 検索 UI 利用者 (API 互換維持のためクライアント変更なし)。開発者は評価基盤で改善幅を定量確認する。

**Impact**: 現行の「単系統 (text_semantic) ベクトル検索」を「LLM クエリ書き換え + 2 系統 (text_semantic / image_semantic) RRF 融合検索」に変更する。Qdrant コレクション・インデックス・レスポンススキーマは変更しない。

### Goals
- 日本語クエリを英語キャプション文体へ LLM 書き換えし、SigLIP2 の英語アラインメントを活かす
- 保存済みで未使用の image_semantic (クロスモーダル検索) を検索に参加させ RRF 融合する
- 評価ゲート: tag_miss nDCG@10 > 0.109、tag_hit nDCG@10 ≥ 0.759 (baseline 0.779 − 許容 0.02)

### Non-Goals
- 再インデックス・埋め込みモデル変更・キャプション再生成 (Phase 2 スコープ)
- BM25 sparse vector の導入 (Phase 2)
- 「該当なし」判定・スコア閾値 (Phase 3)
- 検索 UI の変更
- 書き換え後英語トークンの Reranker (freeform マッチ) への活用 — Phase 1 評価後の改善候補

## Architecture

### Existing Architecture Analysis
- 検索フロー (`services/search/app.py::search_artworks`): クエリ分解 → テキスト埋め込み → Qdrant 検索 → ルールベースリランク。Phase 0.5 でフィルタ 0 件時のベクトル検索フォールバックを実装済み
- `shared/qdrant/repository.py::search` は `query_points(using="text_semantic")` の単系統。`_build_filter` による prefilter は流用する
- 維持すべき制約: Reranker (`services/search/reranker.py`) はベクトルスコアをコサイン [0,1] として重み合成 (`_W_VECTOR=0.65`) し、match_reasons「雰囲気が近い」は score≥0.5 で判定する
- オフライン/オンライン分離 (steering tech.md): LLM 書き換えはオンラインパスに入るため、タイムアウト + フォールバックで可用性を守る

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    Client --> SearchAPI[Search API app py]
    SearchAPI --> QueryParser
    SearchAPI --> QueryRewriter
    QueryRewriter --> LMStudio[LM Studio chat API]
    SearchAPI --> EmbeddingClient
    EmbeddingClient --> EmbeddingService[SigLIP2 Embedding Service]
    SearchAPI --> QdrantRepository
    QdrantRepository --> Qdrant[Qdrant query batch points]
    SearchAPI --> RRFFusion[RRF Fusion pure function]
    SearchAPI --> Reranker
```

**Architecture Integration**:
- Selected pattern: 既存のオーケストレーション (app.py が直列フローを統括) を維持し、ステップを 2 つ追加 (書き換え・融合)
- Domain boundaries: QueryRewriter = LLM 通信とプロンプトの単一責務 / RRF 融合 = 純関数 (I/O なし) / QdrantRepository = ベクトル DB 操作のみ
- Existing patterns preserved: httpx クライアント + Settings 注入 (VLMClient と同型)、構造化ログ、prefilter 構築
- New components rationale: VLMClient は画像入力前提のため、テキスト専用の QueryRewriter を新設 (research.md Decision 3)
- Steering compliance: サービス分離・shared 共通化・型ヒント必須・モック単体テストの各原則に従う

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| Backend / Services | Python 3.11 + FastAPI (既存) | 検索オーケストレーション拡張 | 新規依存なし |
| LLM | LM Studio OpenAI 互換 API (既存基盤) | 日本語→英語クエリ書き換え | search サービスに `LM_STUDIO_URL` 追加 (compose) |
| Data / Storage | Qdrant server 1.17.0 / qdrant-client 1.17.1 (既存) | `query_batch_points` で 2 系統を 1 RPC 検索 | バージョン対応は実機確認済み (research.md) |

## System Flows

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Search API
    participant R as QueryRewriter
    participant E as Embedding Service
    participant Q as Qdrant

    C->>A: POST api artworks search
    A->>A: QueryParser parse
    A->>R: rewrite query
    alt 書き換え成功
        R-->>A: 英語キャプション風クエリ
    else 失敗 タイムアウト
        R-->>A: None 元クエリで継続
    end
    A->>E: embed_text 書き換え後または元クエリ
    E-->>A: query vector 1152
    A->>Q: query_batch_points text_semantic image_semantic prefilter
    Q-->>A: 2 系統の候補リスト各コサイン付き
    A->>A: RRF 融合 k60 上位limit件 コサインはmax保持
    alt フィルタありかつ融合結果0件
        A->>Q: フィルタなしで再検索
    end
    A->>A: Reranker 既存重み合成
    A-->>C: SearchResponse parsed_query に rewritten_query
```

フロー上の決定: 書き換え失敗は検索を止めない (5.1)。`rewrite_enabled=False` の場合は書き換えステップをスキップし、書き換え失敗時と同一の劣化パス (元クエリ埋め込みで 2 系統融合) に合流する (5.3) — LLM なしで「融合のみ」の効果を測る切り戻し手段を兼ねる。フィルタ 0 件フォールバックは融合検索に対して 1 回のみ (2.4)。埋め込みは 1 回だけ生成し両系統に使う (research.md Decision 2)。

**Reranker への入力 (3.3)**: Reranker は従来どおり元クエリ由来の `parsed` (モチーフ/色/明るさ/クエリトークン) のみを使用する。`rewritten_query` は検索系統 (埋め込み生成) にのみ使用し、リランキングには関与させない — 既存挙動の維持を保証するため。書き換え後英語トークンを freeform_keywords マッチに活用する案は Phase 1 評価後の改善候補とする。

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1, 1.2 | LLM 書き換え実行 | QueryRewriter | `rewrite()` | 書き換えステップ |
| 1.3, 1.4 | 失敗/タイムアウト時継続 | QueryRewriter, Search API | `rewrite()` が None 返却 | alt 失敗分岐 |
| 1.5 | 前後クエリのログ | Search API | 構造化ログ | — |
| 1.6 | parsed_query へ露出 | ParsedQuery モデル | `rewritten_query` フィールド | レスポンス |
| 2.1, 2.2 | 2 系統検索 + RRF | QdrantRepository, RRF Fusion | `search_multi()`, `fuse_rrf()` | batch 検索→融合 |
| 2.3 | prefilter 両系統適用 | QdrantRepository | `_build_filter` 流用 | batch 検索 |
| 2.4 | 0 件フォールバック | Search API | 既存ロジック移植 | alt 0件分岐 |
| 2.5 | 融合上位を Reranker へ | Search API, RRF Fusion | `fuse_rrf()` 戻り値 | リランク |
| 3.1–3.4 | API/挙動互換・再インデックス不要 | 全コンポーネント | スキーマ additive のみ | 全体 |
| 4.1–4.4 | 評価ゲート | (開発プロセス) scripts/eval_search.py | — | — |
| 5.1–5.4 | 劣化動作・運用性 | QueryRewriter, Settings | 環境変数 / ログ / readyz 非依存 | alt 失敗分岐 |

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|--------------|--------|--------------|------------------|-----------|
| QueryRewriter | search / 新規 | 日本語→英語キャプション風書き換え | 1.1–1.4, 5.1–5.3 | LM Studio (P1, optional) | Service |
| RRF Fusion | search / 新規 (純関数) | N 系統の候補を RRF 統合 | 2.2, 2.5 | なし | Service |
| QdrantRepository.search_multi | shared/qdrant / 拡張 | 2 named vectors の一括検索 | 2.1, 2.3 | Qdrant (P0) | Service |
| Search API orchestration | search / 拡張 | ステップ統合・フォールバック・ログ | 1.5, 2.4, 3.1–3.3, 5.1 | 上記全部 | API |
| ParsedQuery / Settings / compose | shared / 拡張 | additive フィールド・設定追加 | 1.6, 5.3 | — | State |

### search / QueryRewriter

| Field | Detail |
|-------|--------|
| Intent | 日本語クエリを VLM キャプション文体の英語記述へ書き換える |
| Requirements | 1.1, 1.2, 1.3, 1.4, 5.1, 5.2, 5.3 |

**Responsibilities & Constraints**
- LM Studio OpenAI 互換 chat API への通信とプロンプト管理のみを担う
- 失敗 (接続・タイムアウト・空応答・例外) は例外を漏らさず None を返す — 呼び出し側が劣化継続を判断
- /readyz・lifespan に関与しない (オプショナル依存)

**Dependencies**
- External: LM Studio chat completions API — 書き換え推論 (P1, 停止時も検索継続)
- Inbound: Search API — 検索リクエストごとに呼び出し (P0)

**Contracts**: Service [x]

##### Service Interface
```python
class QueryRewriter:
    def __init__(self, settings: Settings) -> None: ...
    def rewrite(self, query: str) -> str | None:
        """日本語クエリを英語キャプション風記述に書き換える。

        Returns: 書き換え後テキスト。失敗時は None (例外は送出しない)。
        """
    def close(self) -> None: ...
```
- Preconditions: query は空でない (API 層で検証済み)
- Postconditions: 戻り値は None または非空英語テキスト。所要時間と成否を構造化ログに記録
- Invariants: settings.rewrite_timeout_s を超えてブロックしない

**Implementation Notes**
- Integration: VLMClient と同じ httpx + Settings 注入パターン。プロンプトはキャプション例 few-shot 付きで「1-2 文の英語視覚記述 + 主要キーワード」を出力させる
- Validation: 単体テストは httpx をモック。成功/タイムアウト/不正応答/空応答の 4 系統
- Risks: モデルにより書き換え品質が変動 — モデル名は設定可能にし評価で選定

### search / RRF Fusion (純関数)

| Field | Detail |
|-------|--------|
| Intent | 複数系統の SearchResult リストを RRF で単一ランキングへ統合 |
| Requirements | 2.2, 2.5 |

**Contracts**: Service [x]

##### Service Interface
```python
def fuse_rrf(
    branches: list[list[SearchResult]],
    limit: int,
    k: int = 60,
) -> list[SearchResult]:
    """RRF (score = Σ 1/(k + rank)) で統合し上位 limit 件を返す。

    同一 artwork_id が複数系統に出現した場合、SearchResult.score には
    各系統のコサインの最大値を保持する (Reranker のコサイン前提を維持)。
    """
```
- Preconditions: 各 branch はスコア降順
- Postconditions: 戻り値は RRF スコア降順・重複なし・len ≤ limit。score フィールドはコサイン [0,1]
- Invariants: 入力リストを破壊しない (純関数)

**Implementation Notes**
- Integration: services/search 配下に配置 (fusion.py)。N 系統対応で設計し将来の系統追加 (元クエリ併用・BM25) に備える
- Validation: 重複統合・空系統・単一系統のエッジケースを単体テスト
- Risks: text-text と cross-modal のコサイン分布差で max() が偏る可能性 — 評価ゲートで検出 (research.md Risks)

### shared/qdrant / QdrantRepository.search_multi

| Field | Detail |
|-------|--------|
| Intent | 同一クエリベクトルで複数 named vectors を 1 RPC で検索 |
| Requirements | 2.1, 2.3 |

**Contracts**: Service [x]

##### Service Interface
```python
def search_multi(
    self,
    query_vector: list[float],
    using: list[str],            # 例: ["text_semantic", "image_semantic"]
    filters: SearchFilters | None,
    limit: int,                  # 系統ごとの取得件数
) -> list[list[SearchResult]]:
    """query_batch_points で各 named vector を検索し系統別リストを返す。"""
```
- Preconditions: using は当該コレクションに存在する named vector 名
- Postconditions: 戻り値は using と同順・同数。各リストはコサイン降順。filters は全系統に同一適用
- Invariants: 既存 `search()` は変更せず残す (他呼び出し元・テストへの影響回避)

**Implementation Notes**
- Integration: エイリアス解決・`_build_filter`・SearchResult 変換は既存実装を共有
- Validation: 既存 test_qdrant_repository.py のパターン (クライアントモック) を踏襲
- Risks: なし (additive 追加)

### search / Search API orchestration (app.py 拡張)

| Field | Detail |
|-------|--------|
| Intent | 書き換え→埋め込み→2系統検索→融合→フォールバック→リランクの統括 |
| Requirements | 1.5, 2.4, 3.1, 3.2, 3.3, 5.1 |

**Contracts**: API [x]

##### API Contract
| Method | Endpoint | Request | Response | Errors |
|--------|----------|---------|----------|--------|
| POST | /api/artworks/search | SearchRequest (変更なし) | SearchResponse (parsed_query に rewritten_query を追加: additive) | 422, 503 (既存どおり) |

**Implementation Notes**
- Integration: 系統ごとの取得件数は `max(limit, 2 * limit)` を初期値とし定数化。フィルタあり 0 件時はフィルタなしの融合検索を 1 回だけ再実行 (Phase 0.5 ロジックの移植)
- Validation: 既存 test_search_service.py のモックパターンで書き換え失敗時・フォールバック時の分岐を検証
- Risks: ステップ増による app.py 肥大 — 書き換え/融合をモジュール分離することで関数は直列呼び出しに留める

## Data Models

### Data Contracts & Integration
- `ParsedQuery` に `rewritten_query: str | None = None` を追加 (additive、既存クライアントへ影響なし — 3.1, 1.6)
- `Settings` に追加: `rewrite_enabled: bool = True` / `rewrite_model: str = ""` (空なら `lm_studio_model`) / `rewrite_timeout_s: float = 5.0` (5.3)
- docker-compose: search サービスに `LM_STUDIO_URL` ほか上記環境変数を追加
- Qdrant スキーマ・payload・ベクトル定義: **変更なし** (3.4)

## Error Handling

### Error Strategy
- QueryRewriter 内で全例外を捕捉し None 返却 + warning ログ (タイムアウトは httpx.Timeout で強制) — 検索可用性を最優先 (5.1)
- Qdrant / Embedding Service の障害は既存どおり 503 (変更なし)
- フィルタ 0 件は障害ではなく劣化動作としてフォールバック + info ログ (2.4)

### Monitoring
- 構造化ログ: `query_rewrite` イベント (元クエリ・書き換え結果・所要 ms・成否) / `fusion_search` イベント (系統別ヒット数・融合後件数・フォールバック有無) — 1.5, 5.2

## Testing Strategy

### Unit Tests
1. QueryRewriter: 成功 / タイムアウト / 接続失敗 / 空応答 → None (httpx モック)
2. fuse_rrf: 重複統合とコサイン max 保持 / 空系統 / limit 切り詰め / 入力非破壊
3. search_multi: using 順序保証・filters 全系統適用 (クライアントモック)
4. ParsedQuery: rewritten_query の additive 互換 (デフォルト None)

### Integration Tests
1. app.py: 書き換え成功時に埋め込みへ渡るクエリが書き換え後である
2. app.py: 書き換え失敗時に元クエリで検索が継続する (5.1)
3. app.py: フィルタあり 0 件 → フィルタなし融合検索フォールバック (2.4)
4. レスポンススキーマ後方互換 (既存フィールド不変・rewritten_query 追加)

### Performance / Quality
1. `scripts/eval_search.py --label phase1` で nDCG ゲート判定 (4.1–4.3)
2. 書き換えレイテンシをログから集計し、タイムアウト初期値 (5s) の妥当性を確認
3. `rewrite_enabled=False` (融合のみ) でも計測し、書き換えと融合の寄与を要因分解する
4. (任意) Decision 2 の代替埋め込み戦略との A/B 比較

## Performance & Scalability
- 追加レイテンシ = LLM 書き換え (目標 p95 < 2s、上限 timeout 5s) + batch 検索の系統増分 (軽微)。380 件規模では Qdrant 側影響は無視できる
- 書き換え結果の単純な in-memory キャッシュは YAGNI として見送り (同一クエリ反復はまれ)。評価で必要性が出れば追加
