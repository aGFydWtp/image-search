# Gap Analysis: query-rewrite-rrf-fusion

分析日: 2026-06-10 / 対象: requirements.md (Requirement 1–5)

## 1. 現状調査サマリ

| 資産 | 場所 | 状態 |
|---|---|---|
| 検索オーケストレーション | `services/search/app.py::search_artworks` | クエリ分解→埋め込み→検索→リランクの直列フロー。0件フォールバック実装済み |
| ベクトル検索 | `shared/qdrant/repository.py::search` | `query_points(using="text_semantic")` 単系統のみ。prefetch/fusion 未使用 |
| named vectors | `artworks_*` コレクション | `image_semantic` / `text_semantic` (1152, COSINE) 両方保存済み — **再インデックス不要の根拠** |
| LM Studio クライアント | `shared/clients/vlm.py::VLMClient` | OpenAI 互換 chat API 呼び出し (`_call_api`)、httpx、リトライ、thinking モデル対応。ただし画像入力前提 |
| 設定 | `shared/config.py::Settings` | `lm_studio_url` / `lm_studio_model` が既に存在 (search サービスでも利用可) |
| docker-compose | `docker-compose.yml` | **search サービスに LM_STUDIO_URL 未定義** (ingestion のみ) — 追加必要 |
| 評価基盤 | `scripts/eval_search.py`, `config/eval_queries.json` | 実装済み。baseline / phase0.5-bugfix 計測済み |
| バージョン | qdrant-client 1.17.1 / Qdrant server 1.17.0 | `Prefetch` / `FusionQuery(RRF)` 両方サポート確認済み |

## 2. Requirement-to-Asset Map

| 要件 | 既存資産 | ギャップ |
|---|---|---|
| R1 LLM クエリ書き換え | VLMClient の API 呼び出しパターン、Settings | **Missing**: テキスト専用の書き換えクライアント + プロンプト。VLMClient は画像前提のため流用ではなく同パターンの新クラスが妥当 |
| R1.6 parsed_query への露出 | `shared/models/search.py::ParsedQuery` | **Missing**: 追加フィールド (additive、後方互換) |
| R2 2系統検索 + RRF | repository.search、両 named vectors | **Missing**: prefetch×2 + FusionQuery(RRF) への書き換え。クライアント/サーバは対応済み |
| R2.3 prefilter 両系統適用 | `_build_filter` | 流用可 (prefetch ごとに同一 filter を渡す) |
| R2.4 0件フォールバック | app.py (Phase 0.5 実装) | 融合検索版への移植のみ |
| R3 互換性 | SearchResponse スキーマ、Reranker | **Constraint**: RRF 融合後のスコアは順位ベース (~1/60 スケール) で、Reranker の `_W_VECTOR=0.65` と match_reasons の「雰囲気が近い」閾値 (score≥0.5) がコサイン [0,1] 前提 → スコア整合の設計判断が必要 |
| R4 評価ゲート | 評価基盤一式 | ギャップなし |
| R5 劣化動作・運用性 | 構造化ログ (`shared/logging`)、環境変数パターン、/readyz | **Missing**: 書き換え失敗時 try/except + タイムアウト設定のみ。基盤は揃っている |

## 3. 実装アプローチ

### Option A: 既存拡張のみ
repository.search に fusion を追加し、書き換えは app.py 内の関数で実装。
- ✅ 最小ファイル数 ❌ app.py が肥大、書き換えロジックの単体テストがしにくい

### Option B: 新規コンポーネント中心
SearchPipeline クラスを新設しフロー全体を移設。
- ✅ 責務分離が最もきれい ❌ 本フェーズの規模に対して過剰、テスト書き直し範囲が大きい

### Option C: ハイブリッド (推奨)
- 新規: `services/search/query_rewriter.py` (QueryRewriter — VLMClient と同じ httpx + OpenAI 互換 API パターン、フォールバック内蔵)
- 拡張: `repository.search` (prefetch×2 + RRF、シグネチャ互換)、`app.py` (書き換えステップ挿入)、`ParsedQuery` (additive フィールド)、docker-compose (search に LM_STUDIO_URL)
- ✅ 既存パターン踏襲・変更範囲明確 ❌ スコア整合の設計判断が必要 (下記 Research)

## 4. 工数・リスク

- **工数: M** — 新パターン (fusion API) + LLM 統合 + スコア整合の設計判断を含むため
- **リスク: Medium** — 技術は確認済みだが、(a) RRF スコアとリランカーの整合、(b) LLM 書き換えのオンラインレイテンシが未実測

## 5. Research Needed (設計フェーズへ持ち越し)

1. **RRF スコア整合**: 融合スコア (順位ベース) を Reranker / match_reasons にどう渡すか — 候補: (a) RRF は候補選定のみに使い再ランクはアプリ側、(b) スコア正規化、(c) match_reasons 閾値の再設計
2. **埋め込み戦略**: 書き換え後英語クエリと元クエリのどちらを text_semantic / image_semantic に当てるか (英語×image_semantic が本命。text_semantic は元クエリ併用の価値があるか)
3. **書き換えプロンプト設計**: キャプション文体 (VLM 生成英語) への寄せ方、few-shot 例、出力フォーマット
4. **書き換え用モデル選定とレイテンシ実測**: LM Studio 上の軽量テキスト LLM vs Qwen2.5-VL 流用。タイムアウト初期値の根拠
5. **RRF パラメータ**: prefetch limit (limit×何倍取るか)

## 6. 設計フェーズへの推奨

Option C を推奨。設計の中心論点は Research 1 (スコア整合) と 2 (埋め込み戦略)。評価基盤が既にあるため、設計内の選択肢は実測で決められる (例: 埋め込み戦略 2〜3 案を eval_search.py で比較)。
