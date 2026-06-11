# Research & Design Decisions

## Summary
- **Feature**: `caption-embedding-offline-eval`
- **Discovery Scope**: Extension (既存評価基盤の拡張、新規評価経路の追加)
- **Key Findings**:
  - Ruri v3 / BGE-M3 / multilingual-e5 はいずれも sentence-transformers で dense 埋め込みを取得可能。プロジェクトの `embedding` extra (transformers>=4.49) は Ruri v3 の要件 (transformers>=4.48) を既に満たす
  - 既存 `eval_search.py` は検索 API 全体を計測する経路のため単系統比較に使えない。380 件規模ではインメモリ・ブルートフォース類似度計算が最小かつ本番無影響
  - 日本語キャプションは VLM 画像再抽出で生成する (Phase 2 本実装と同じデータ生成経路)。json_schema を使わない素のテキスト生成にすることで phase1 で確認された「thinking と json_schema の干渉」を回避

## Research Log

### Ruri v3 (cl-nagoya/ruri-v3-310m) の使用法
- **Context**: Req 1-2 のプレフィックス仕様と依存バージョンの確認 (gap-analysis の Research Needed)
- **Sources Consulted**: [HuggingFace モデルカード](https://huggingface.co/cl-nagoya/ruri-v3-310m) (2026-06-11 取得)
- **Findings**:
  - 1+3 プレフィックス方式: `""` (意味)、`"トピック: "` (分類)、`"検索クエリ: "` (検索クエリ)、`"検索文書: "` (検索文書)
  - 依存: `transformers>=4.48.0` + `sentence-transformers`。flash-attn は GPU 用オプション (Mac では不要)
  - 768 次元、最大 8192 トークン、コサイン類似度
  - CUDA/CPU 対応を明記。MPS は sentence-transformers 側の標準サポート範囲 (要実機確認 → タスクに含める)
- **Implications**: 検索用途では `検索クエリ: ` / `検索文書: ` を必ず付与する。次元数が構成ごとに異なる (768 vs 1024 vs 1152) ため、評価ハーネスは次元を構成から固定せず実測値で扱う

### BGE-M3 (BAAI/bge-m3) の dense 取得
- **Context**: dense のみを sentence-transformers で出せるか、FlagEmbedding が必要か
- **Sources Consulted**: [HuggingFace モデルカード](https://huggingface.co/BAAI/bge-m3) (2026-06-11 取得)
- **Findings**:
  - dense のみなら `SentenceTransformer("BAAI/bge-m3")` で取得可能。FlagEmbedding は sparse/ColBERT 併用時のみ必要
  - プレフィックス不要 ("no longer requires adding instructions to the queries")
  - 1024 次元、最大 8192 トークン
- **Implications**: 本スペックは dense 単系統比較のため sentence-transformers に統一でき、FlagEmbedding の依存追加は不要。sparse (lexical weights) の評価は Phase 2 本実装スコープに残す

### multilingual-e5-large のプレフィックス
- **Context**: Req 1-2
- **Sources Consulted**: intfloat/multilingual-e5-large モデルカード (既知仕様、計画ドキュメントでも引用済み)
- **Findings**: `"query: "` / `"passage: "` プレフィックス必須。1024 次元、最大 512 トークン (キャプション 1-2 文なら十分)
- **Implications**: プレフィックスは構成定義のフィールドとして外部化する (Req 1-3)

### 単系統評価経路の方式
- **Context**: Req 3-3 (融合なし単系統) / 3-4 (本番無影響) を満たす検索経路の選定
- **Sources Consulted**: `scripts/eval_search.py`, `shared/qdrant/repository.py`, gap-analysis Option A/B/C
- **Findings**: 対象 380 件 × 34 クエリ。正規化済みベクトルの行列積で全件コサイン類似度を出すのに専用インフラは不要
- **Implications**: インメモリ・ブルートフォース方式 (Option B) を採用。Qdrant への書き込みゼロで Req 2-3 / 3-4 が構造的に保証される

### 日本語キャプション生成方式
- **Context**: Req 2。gap-analysis で (a) VLM 画像再抽出 vs (b) LLM 翻訳が未決定だった
- **Sources Consulted**: `docs/eval-results/phase1-summary.md` (thinking と json_schema の干渉)、`shared/clients/vlm.py`、`services/ingestion/aic_seeder.py`
- **Findings**:
  - Phase 2 本実装では VLM が日本語キャプションを直接生成する計画のため、(b) 翻訳で評価すると「翻訳調キャプション」の品質を測ることになり本実装との乖離リスクがある
  - phase1 知見: thinking 有効モデル + json_schema は思考が caption に混入する。ただしキャプション**のみ**を求める素のテキスト生成なら json_schema 不要で、この干渉を回避できる
  - 画像バイナリは AIC IIIF URL (`aic_seeder.py:202`) から再取得可能
- **Implications**: (a) VLM 画像再抽出を採用。プロンプトは日本語キャプション専用 (タグ抽出なし・JSON なし)。LM Studio の応答は `content` フィールドのみ使用し、空応答は失敗として記録 (phase1 と同じ方針)

### クエリ書き換え併用 (Req 3-6) の計測マトリクス
- **Context**: 全構成 × {書き換えあり/なし} は計測回数が倍増する
- **Findings**: 書き換えは Phase 1 で本番導入済みのため、Phase 2 の実運用は「書き換えあり」が前提。一方、埋め込みモデル自体の比較には「書き換えなし」が純粋
- **Implications**: 書き換え後クエリを**事前に 1 回だけ生成してファイルに固定**し、全構成で同一の書き換えテキストを共有する (公平性 + 再現性 + LM Studio 依存を計測ループから排除)。計測は全構成 × {raw, rewritten} のフルマトリクスとする (34 クエリ × 380 件なら計算コストは無視できる)

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| A: eval_search.py 拡張 | 既存スクリプトにモード追加 | ファイル集約 | torch 依存混入で責務崩壊、回帰リスク | 不採用 |
| B: 新規スクリプト群 + インメモリ計算 | 評価専用の独立スクリプト | 本番無影響が構造的に保証、回帰ゼロ | ファイル数増、指標関数の共有化が必要 | **採用** |
| C: 一時 Qdrant コレクション | 評価用コレクションで API 近似経路 | 本実装に近い挙動 | 380 件に過剰、本番インスタンスへ書き込み発生 | 不採用 |

## Design Decisions

### Decision: インメモリ・ブルートフォース単系統評価 (Option B)
- **Context**: Req 3-3 / 3-4。融合・フィルタ・リランカーの影響を排除した埋め込み品質の比較が必要
- **Alternatives Considered**: gap-analysis Option A / C (上表)
- **Selected Approach**: キャプション全件と評価クエリを各モデルで埋め込み、正規化ベクトルの行列積でランキングを生成して既存指標関数で採点
- **Rationale**: 380 件規模で Qdrant を介す必然性がなく、本番無影響の要件を構造的に満たす
- **Trade-offs**: Qdrant の HNSW 近似挙動は再現しないが、本スペックの目的 (モデル間の相対比較) には全探索の方が正確
- **Follow-up**: Phase 2 本実装時に勝者構成を Qdrant 上で再確認する

### Decision: 日本語キャプションは VLM 画像再抽出 (素のテキスト生成)
- **Context**: Req 2。(B) Ruri 案の前提データ生成方式
- **Alternatives Considered**:
  1. VLM 画像再抽出 — Phase 2 本実装と同じ経路
  2. 英語キャプションの LLM 翻訳 — 軽量だが翻訳調になり本実装と乖離
- **Selected Approach**: 1。日本語キャプションのみを求める専用プロンプトで json_schema を使わず生成
- **Rationale**: 評価対象を本実装の実態に揃える。json_schema を外すことで thinking 干渉問題を回避
- **Trade-offs**: 380 件 × VLM 推論の生成時間 (1 件数秒 × 380 ≒ 30-60 分)。チェックポイントで分割実行可能にする
- **Follow-up**: 生成キャプションの目視サンプル確認 (10 件程度) をタスクに含める

### Decision: 書き換えクエリの事前固定ファイル化
- **Context**: Req 3-6 / 5-4。構成間の公平比較と再現性
- **Selected Approach**: `QueryRewriter` で 34 クエリを一括書き換えしてファイル保存。評価ハーネスはファイルを読むだけで LM Studio に依存しない
- **Rationale**: 書き換えの揺らぎ (LLM 非決定性) が構成比較を汚染しない。再実行時も同一テキストで Req 5-4 を満たす
- **Trade-offs**: 書き換え品質そのものの分散は捉えられないが、それは Phase 1 で評価済み

### Decision: 依存は optional-dependencies `eval` extra に隔離
- **Context**: Req 1 (新規モデル推論)。本体依存を汚さない
- **Selected Approach**: `pyproject.toml` に `eval = ["sentence-transformers>=3.0", "numpy>=1.26"]` を追加 (torch/transformers は sentence-transformers が連れてくる)
- **Rationale**: 既存の `embedding` extra と同じ隔離パターン。サービスコンテナのイメージサイズに影響しない

## Risks & Mitigations
- MPS での各モデル動作が未検証 — 最初のタスクで 3 モデルのスモークテスト (1 文埋め込み) を行い、問題があれば CPU フォールバック (380 件規模なら CPU でも許容)
- 日本語キャプション品質が低い場合 (B) 案の評価が不当に悪化 — 生成後に目視サンプル確認の検証ステップを挟む
- SigLIP2 ベースラインの単系統値が既存 baseline.json と異なり混乱を招く — 結果レポートで計測プロトコルの違いを明記する (Req 1-4 の比較は同一プロトコル内で行う)
- e5 の最大 512 トークン制約 — キャプションは 1-2 文のため実害なし。超過時は truncation を許容

## References
- [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) — プレフィックス仕様・依存バージョン
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) — dense 取得方法・プレフィックス不要
- [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) — query/passage プレフィックス
- [docs/search-quality-improvement.md](../../../docs/search-quality-improvement.md) — Phase 2 計画と候補モデル選定根拠
- [docs/eval-results/phase1-summary.md](../../../docs/eval-results/phase1-summary.md) — thinking/json_schema 干渉の知見
