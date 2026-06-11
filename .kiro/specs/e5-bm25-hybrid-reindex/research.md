# Research & Design Decisions

## Summary
- **Feature**: `e5-bm25-hybrid-reindex`
- **Discovery Scope**: Extension (既存検索/インジェスション/再インデックス基盤の拡張)
- **Key Findings**:
  - fastembed の `Qdrant/bm25` は **IDF を Qdrant サーバ側で計算** (`SparseVectorParams(modifier=IDF)` 必須) するため、コーパス統計の自前管理が不要。gap-analysis 論点 2 の Option B (自前 IDF) の存在理由が消滅
  - `search_multi` の「単一 dense ベクトル共用」前提が本件で崩れる (e5 / SigLIP2 / sparse の 3 種類のクエリ表現)。Repository API を「系統名 → クエリ表現」の形に拡張する (gap-analysis 論点 3 Option A)
  - 再インデックスの populate を「旧コレクションから scroll して変換」方式にすることで、VLM 再抽出 (キャプション非決定性) と画像再ダウンロードを完全回避でき、Req 3.5 (image_semantic 不変) をベクトルの**そのままコピー**で構造的に保証できる

## Research Log

### fastembed Qdrant/bm25 の仕様
- **Context**: Req 2 (BM25 sparse) のライブラリ選定 (gap-analysis Research Needed #1)
- **Sources Consulted**: [Qdrant/bm25 (HuggingFace)](https://huggingface.co/Qdrant/bm25) (2026-06-11 取得)、[Qdrant Hybrid Search Demo](https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/)
- **Findings**:
  - `SparseTextEmbedding(model_name="Qdrant/bm25")` で文書・クエリとも埋め込み可能 (`embed` / `query_embed`)。出力は indices + values の sparse 表現
  - **コレクション側に `SparseVectorParams(modifier=Modifier.IDF)` の設定が必須**。IDF は Qdrant がコレクション全体から計算するため、新規インジェストで自動更新される
  - 英語 (Snowball ステマー)。本件の対象は英語キャプション + 英語正規化タグ + 書き換え後英語クエリのため適合
  - onnxruntime ベースで torch 不要 (軽量)。検索サービス側でのクエリ sparse 化もミリ秒オーダー
- **Implications**: BM25 生成はインジェスション/検索の両プロセスにローカル組み込み (HTTP サービス不要)。コレクションスキーマに sparse named vector `bm25` を追加

### Qdrant sparse + dense 混在検索
- **Context**: 3 系統を 1 RPC で検索できるか (gap-analysis Research Needed #3)
- **Sources Consulted**: [Qdrant Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/)、既存 `shared/qdrant/repository.py:179-218`
- **Findings**: `query_batch_points` の各リクエストは `using` で named vector を指定でき、dense は `list[float]`、sparse は `SparseVector(indices, values)` を query に渡せる。フィルタは各リクエストに個別適用可能 (既存パターン踏襲)
- **Implications**: 既存の「1 RPC バッチ + アプリ側 `fuse_rrf`」構成を維持したまま 3 系統化できる。Qdrant ネイティブ FusionQuery への移行は不要 (Phase 1 検証済み挙動とリランカー連携を保全)

### e5 のオンライン推論経路
- **Context**: クエリ側 e5 埋め込み (Req 1.3) の提供方式 (gap-analysis 論点 1)
- **Sources Consulted**: `services/embedding/app.py` / `encoder.py`、`scripts/eval_caption_embedding.py` (MPS 動作実績)
- **Findings**:
  - 既存サービスは単一 global エンコーダだが、FastAPI lifespan でのモデル保持構造は複数化可能
  - e5-large は sentence-transformers で MPS 動作確認済み (オフライン評価で実績)。モデルサイズ ~2.2GB、クエリ 1 文の埋め込みは MPS で数十 ms オーダー (オフライン評価の 68 クエリが数秒で完了)
  - プレフィックス (`query: ` / `passage: `) をサービス側で付与すれば、インジェスト経路と検索経路の構成一致 (Req 1.6) がエンドポイント契約として保証される
- **Implications**: 既存埋め込みサービスに e5 エンコーダを同居させ、kind (query|passage) を受ける新エンドポイントを追加 (論点 1 Option C)。sentence-transformers 依存は `embedding` extra に追加 (eval extra と独立)

### 再インデックス populate の方式
- **Context**: Req 3.5 (image_semantic 不変)・gap-analysis Constraint A (catchup 非互換)・Unknown (再推論 vs 流用)
- **Sources Consulted**: `services/ingestion/reindex.py`、`shared/qdrant/repository.py` (scroll / upsert)
- **Findings**:
  - フルパイプライン再実行は VLM 再抽出を伴い、キャプション・タグが非決定的に変わる → 評価セットの正解集合 (キャプション正規表現由来) が壊れ、オフライン比較の前提も崩れる。**不採用**
  - 旧コレクションを scroll すれば payload (caption・タグ全部) と image_semantic ベクトルをそのまま取得できる。新規に計算が必要なのは text_semantic (e5) と bm25 のみ
- **Implications**: 「scroll 変換 populate」(migrate モード) を reindex CLI に追加。payload・image_semantic はコピー、text_semantic / bm25 のみ新規計算。VLM・LM Studio・Firebase 不要で決定論的、380 件なら数分

### ValidationGate / catchup への影響
- **Context**: gap-analysis Constraint A/B
- **Findings**:
  - `config/reindex_samples.json` のサンプルベクトルは 1152 次元固定 → text_semantic が 1024 次元になると検証クエリが次元不一致で失敗する。サンプル再生成 (e5 1024 次元) が必須
  - catchup は旧→新へベクトルをそのまま複製するため次元変更と非互換。本件の移行中はインジェスト凍結 (論点 4 Option B) とし、runbook に注記
- **Implications**: ValidationGate のサンプル再生成手順をタスク化。catchup 改修はスコープ外 (将来のスキーマ互換再インデックスでは引き続き有効)

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| A: 全コンポーネント拡張 (採用) | 既存サービス/Repository/CLI に e5・sparse・migrate モードを追加 | サービス数不変、確立パターン流用、変更が各層で局所 | embedding サービスのメモリ増 (~+2.2GB) | gap-analysis 推奨方向 |
| B: e5 専用サービス新設 | 別ポートで text 埋め込みサービス | 責務分離 | ローカル 380 件規模に過剰、compose/運用対象増 | 不採用 |
| C: Qdrant ネイティブ hybrid (FusionQuery) | 融合を Qdrant 側へ | RPC 1 回で完結 | Phase 1 検証済みのアプリ側融合仕様 (重複時スコア保持→リランカー) を放棄 | 不採用 |

## Design Decisions

### Decision: e5 は既存埋め込みサービスに同居し、プレフィックスはサービス側で付与
- **Context**: Req 1.3 / 1.6。クエリ側はオンライン推論が必須
- **Alternatives Considered**: 専用サービス新設 / 検索・インジェスト各プロセスへの直接組み込み
- **Selected Approach**: `services/embedding` にエンコーダレジストリを導入し SigLIP2 と e5 を同居。e5 用エンドポイントは `kind` (query|passage) を受け、Settings のプレフィックスを付与してから埋め込む
- **Rationale**: 全経路 (インジェスト/検索/再インデックス) が同一エンドポイントを使うため構成一致が契約として保証される。重い torch 依存をサービスコンテナに閉じ込める steering 方針とも一致
- **Trade-offs**: サービスのメモリ・起動時間増。許容 (ローカル単一ホスト運用)
- **Follow-up**: 起動ウォームアップとメモリ実測、p95 レイテンシ計測

### Decision: BM25 は fastembed をインジェスト/検索プロセスに直接組み込み
- **Context**: Req 2。sparse 化は軽量 (onnx) で HTTP サービス化の必然性がない
- **Selected Approach**: `shared/` に BM25 エンコーダラッパを新設し、pipeline (文書側: caption + タグ連結) と search app (クエリ側: 書き換え後英語クエリ) が共用。依存 `fastembed` は本体 dependencies に追加
- **Rationale**: IDF はサーバ側 modifier のためエンコーダはステートレス。共有モジュール経由の利用は structure.md の方針どおり
- **Trade-offs**: 検索サービスイメージに onnxruntime が入る (数十 MB 増)。許容
- **Follow-up**: タグ連結の表現 (スペース結合) で十分かを E2E で確認

### Decision: populate は「旧コレクション scroll 変換」(migrate モード)
- **Context**: Req 3.1 / 3.5。フルパイプライン再実行はキャプション非決定性で不適
- **Selected Approach**: 旧コレクションから (payload, image_semantic) を scroll し、caption から e5 text_semantic、caption+タグから bm25 を計算して新コレクションへ upsert
- **Rationale**: 決定論的・高速・外部依存ゼロ (Qdrant と埋め込みサービスのみ)。image_semantic 不変が構造的に保証される
- **Trade-offs**: 新規インジェスト経路 (pipeline) とは別に migrate 経路を持つ (二重化)。ただし変換ロジックは pipeline と同じ部品 (埋め込みクライアント/BM25 エンコーダ) を共用
- **Follow-up**: 移行中のインジェスト凍結を runbook に追記

### Decision: search_multi を「系統名 → クエリ表現」契約に拡張
- **Context**: Req 4.1。単一ベクトル共用前提の崩壊 (gap-analysis 論点 3)
- **Selected Approach**: `search_multi(queries: dict[str, DenseQuery | SparseQuery], ...)` 形式へ変更し、1 RPC (`query_batch_points`) を維持。利用可能な系統のみを渡す (劣化継続は呼び出し側 = search app が制御)
- **Rationale**: 呼び出し元は search app のみで影響局所。アプリ側 `fuse_rrf` (N 系統対応済み) を無改修で流用
- **Trade-offs**: Repository のテスト改修が必要

### Decision: 切替は `search_mode` 設定フラグ、text_semantic のクエリソースは raw 既定 (設計レビュー反映)
- **Context**: validate-design の指摘 3 点 (切替機構の宙吊り / ValidationGate サンプル再生成の所有者不在 / クエリソースとオフライン計測の不整合)
- **Selected Approach**:
  1. `search_mode` (legacy | hybrid) で新旧経路を同一バイナリに共存させ、ロールバック = alias rollback + フラグ戻しと定義
  2. `scripts/build_reindex_samples.py` (BuildReindexSamples) をコンポーネント化しサンプル再生成を所有させる
  3. `text_branch_query_source` (raw | rewritten、既定 raw) を新設。オフライン比較 (e5 raw 0.497 > rewritten 0.480) の最良値を本番経路が再現することを優先し、E2E で両設定を比較して確定する
- **Trade-offs**: legacy 経路の保守が切替完了まで残る (完了後の削除は別途判断)

## Risks & Mitigations
- e5 同居による embedding サービスのメモリ/起動時間増 — ウォームアップ計測をタスク化、問題時は遅延ロードに切替
- 検索レイテンシ増 (SigLIP2 + e5 の 2 回の埋め込み HTTP 呼び出し + sparse 化) — クエリ 1 文の埋め込みは軽量。E2E 計測 (Req 4.5) で p95 < 2s を確認、超過時は 2 呼び出しの並列化で回収
- ValidationGate サンプルの次元不一致 — サンプル再生成をタスクの前提条件として明記 (再生成漏れはゲートが即失敗するため検出は容易)
- BM25 系統が書き換え失敗時に欠落 — 設計上の意図的劣化 (Req 2.3)。dense 2 系統が下支えすることは Phase 1 で実証済み

## References
- [Qdrant/bm25 (HuggingFace)](https://huggingface.co/Qdrant/bm25) — IDF modifier 必須・使用法
- [Qdrant Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/) — sparse + dense 混在クエリ
- [Qdrant Hybrid Search Demo](https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/) — fastembed BM25 + RRF の標準構成
- [docs/eval-results/caption-embedding-summary.md](../../../docs/eval-results/caption-embedding-summary.md) — 採用構成の根拠 (e5 tag_miss nDCG@10 0.497)
- [.kiro/specs/e5-bm25-hybrid-reindex/gap-analysis.md](gap-analysis.md) — 論点 1-4 の比較表
