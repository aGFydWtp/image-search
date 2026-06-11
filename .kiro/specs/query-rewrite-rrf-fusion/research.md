# Research & Design Decisions

## Summary
- **Feature**: `query-rewrite-rrf-fusion`
- **Discovery Scope**: Extension (light discovery + gap-analysis.md の検証結果を引き継ぎ)
- **Key Findings**:
  - qdrant-client 1.17.1 / server 1.17.0 で `Prefetch` / `FusionQuery(RRF)` / `query_batch_points` を実機確認済み
  - 既存 Reranker (`_W_VECTOR=0.65`) と match_reasons 閾値 (score≥0.5) はコサイン [0,1] を前提としており、サーバサイド RRF の融合スコア (順位ベース ~1/60) をそのまま渡せない
  - `Settings.lm_studio_url/lm_studio_model` は共有設定に存在するが、docker-compose の search サービスに `LM_STUDIO_URL` が未定義

## Research Log

### Qdrant 融合 API の選択肢
- **Context**: text_semantic / image_semantic の 2 系統を RRF 統合する方式の決定
- **Sources Consulted**: qdrant-client 1.17.1 実機確認 (models.Prefetch / models.FusionQuery / QdrantClient.query_batch_points)、Qdrant Hybrid Queries ドキュメント
- **Findings**:
  - サーバサイド: `query_points(prefetch=[...], query=FusionQuery(fusion=RRF))` — 1 RPC だが、レスポンスのスコアは融合スコアのみで各系統のコサインが失われる
  - アプリサイド: `query_batch_points` で 2 クエリを 1 RPC に束ね、RRF (k=60) をアプリで計算 — 各系統のコサインを保持できる
- **Implications**: Reranker のコサイン前提を壊さないため、アプリサイド融合を選択 (Decision 1)

### 既存検証済み事項 (gap-analysis.md より)
- named vectors 両系統は保存済み (再インデックス不要)、prefilter は `_build_filter` 流用可、0件フォールバックは Phase 0.5 実装を融合検索へ移植、評価基盤は整備済み (baseline: tag_miss nDCG@10 = 0.109 / tag_hit 0.779)

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| サーバサイド RRF | Qdrant FusionQuery | 標準機能・1 RPC | 系統別コサイン喪失 → Reranker/match_reasons 再設計が必要 | 将来 BM25 sparse 追加時に再検討 |
| アプリサイド RRF (採用) | query_batch_points + アプリ内 RRF | コサイン保持・系統別重み付けの自由度・単体テスト容易 | 融合ロジック (~20行) を自前保守 | Phase 2 でサーバサイドへ移行可能な構造にする |

## Design Decisions

### Decision 1: アプリサイド RRF 融合
- **Context**: 融合後も既存 Reranker (コサイン [0,1] 前提) と match_reasons を変更なしで使う必要がある (要件 3.3)
- **Alternatives Considered**:
  1. サーバサイド FusionQuery — スコア意味論が変わり Reranker 再設計が必要
  2. アプリサイド RRF — コサイン保持、融合は候補選定にのみ使用
- **Selected Approach**: `query_batch_points` で 2 系統を 1 RPC 取得し、RRF (k=60) で候補統合。Reranker へはコサイン (両系統ヒット時は max) を渡す
- **Rationale**: 要件 3 (互換性) を最小変更で満たし、融合ロジックが純関数として単体テスト可能
- **Trade-offs**: 自前融合の保守 vs Reranker 互換性。前者が小さい
- **Follow-up**: text-text と cross-modal のコサイン分布差により max() が一方に偏らないか評価で確認

### Decision 2: 埋め込み戦略 — 書き換え後英語クエリを両系統に使用
- **Context**: 書き換え後クエリと元クエリのどちらをどのベクトルに当てるか
- **Alternatives Considered**:
  1. 英語書き換えクエリ × 両系統 (採用)
  2. 元クエリ×text + 英語×image の混成
  3. 4 系統 (元/英 × text/image)
- **Selected Approach**: 書き換え成功時は英語クエリの埋め込み 1 本を両系統に使用。失敗時は元クエリの埋め込みで両系統 (劣化動作)
- **Rationale**: キャプションは英語であり SigLIP2 は英語学習が 90% — EN-EN (text) / EN-image (cross-modal) が最もアラインする。埋め込み生成 1 回で済みレイテンシ最小
- **Trade-offs**: 元クエリの情報を捨てる。評価で必要と判明すれば 4 系統化は容易 (融合関数は N 系統対応で設計)
- **Follow-up**: eval_search.py で案 1 vs 案 2 を比較するタスクを設ける

### Decision 3: QueryRewriter は新規コンポーネント (VLMClient パターン踏襲)
- **Context**: VLMClient は画像入力前提のため流用不可
- **Selected Approach**: `services/search/query_rewriter.py` に httpx + OpenAI 互換 chat API のテキスト専用クライアントを新設。プロンプトは VLM キャプション文体 (1-2 文の英語視覚記述) への書き換えを few-shot で指示。タイムアウト・接続失敗・空応答時は None を返し呼び出し側が元クエリで継続
- **Rationale**: 既存パターン踏襲で学習コストゼロ、単体テスト容易、/readyz 非依存 (要件 5.4)
- **Follow-up**: LM Studio 上のモデル選定とレイテンシ実測 (タスクフェーズ)。初期タイムアウト 5 秒

## Risks & Mitigations
- LLM 書き換えレイテンシがオンライン検索を遅くする — タイムアウト (設定可、初期 5s) + フォールバック。レイテンシをログで計測
- コサイン分布差 (text-text vs cross-modal) で max() が偏る — 評価ゲート (要件 4) で検出し、必要なら系統別正規化を追加
- 書き換えが検索意図を変えてしまう — 書き換え前後をログ + parsed_query に露出し、評価セットで nDCG 監視

## References
- [Qdrant Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/) — prefetch / RRF
- [docs/search-quality-improvement.md](../../../docs/search-quality-improvement.md) — Phase 1 の根拠と計測値
- [gap-analysis.md](gap-analysis.md) — 要件→資産マップと検証済み事項
