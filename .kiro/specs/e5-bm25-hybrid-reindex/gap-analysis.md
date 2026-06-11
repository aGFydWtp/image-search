# Gap Analysis: e5-bm25-hybrid-reindex

分析日: 2026-06-11

## 1. 現状調査サマリ

| 領域 | 現状 | 所在 |
|---|---|---|
| Qdrant スキーマ | named dense 2 系統 (`image_semantic` / `text_semantic`、両方 `vector_dim=1152`・COSINE)。sparse なし | `shared/qdrant/repository.py:70-88` (`ensure_collection`) |
| ベクトル次元設定 | 単一グローバル `vector_dim: int = 1152` を両系統で共用 | `shared/config.py:52`、`shared/qdrant/factory.py:37-39` |
| テキスト埋め込み生成 | `EmbeddingClient.embed_text(caption)` → SigLIP2 サービス (HTTP) | `services/ingestion/pipeline.py:100`、`shared/clients/embedding.py` |
| SigLIP2 サービス | FastAPI 単一 global エンコーダ (`/embed/image`, `/embed/text`、port 8100) | `services/embedding/app.py`、`encoder.py` (transformers + MPS/CPU) |
| 検索フロー | parse → rewrite (失敗時劣化) → `embed_text` 1 本 → `search_multi(using=["text_semantic","image_semantic"])` → `fuse_rrf` → 0 件フォールバック → リランカー | `services/search/app.py:156-233` |
| RRF 融合 | `fuse_rrf(branches, limit, k=60)` — N 系統対応の純関数 | `services/search/fusion.py:13-44` |
| 再インデックス | orchestrator (create → populate → ValidationGate → alias swap) + catchup + rollback | `services/ingestion/reindex.py`、`shared/qdrant/alias_admin.py`、`shared/qdrant/validation.py` |
| ValidationGate | 件数比 (≥0.9) + サンプルクエリ (`config/reindex_samples.json` の固定ベクトルで `text_semantic` 検索) | `shared/qdrant/validation.py:41-187` |
| BM25/sparse | コード・依存とも存在しない (`fusion.py` のコメントに将来構想のみ) | — |
| e5 推論実績 | sentence-transformers (`eval` extra) で MPS 動作確認済み (オフライン評価) | `scripts/eval_caption_embedding.py` (SentenceTransformersEmbedder) |

## 2. Requirement-to-Asset Map

| Req | 必要能力 | 既存資産 | ギャップ |
|---|---|---|---|
| 1.1-1.2 (文書側 e5 埋め込み) | e5 で 1024 次元 + `passage: ` | pipeline の `embed_text` 呼び出し構造は流用可。e5 推論コードは eval ハーネスに実績あり | **Missing**: e5 のオンライン/インジェスト経路への組み込み。**Constraint**: `vector_dim` が単一グローバルで named vector ごとの次元を表現できない |
| 1.3 (クエリ側 e5) | 検索時に e5 埋め込み (オンライン推論) | SigLIP2 サービスは単一 global エンコーダ | **Missing**: e5 のオンライン推論経路 (サービス拡張 or 別サービス)。steering の「オンラインは軽量クエリに限定」との整合に注意 (クエリ 1 文の埋め込みは軽量だがモデル常駐が必要) |
| 1.5 (構成外部化) | モデル ID・プレフィックス・次元の設定化 | `Settings` (pydantic-settings) パターン確立済み | **Missing**: per-vector 設定フィールドの追加 |
| 2.1 (BM25 生成) | キャプション+タグ → sparse | なし | **Missing**: BM25 sparse 生成 (fastembed 等の依存追加か自前 IDF)。**Research Needed**: ライブラリ選定 |
| 2.2-2.3 (BM25 検索) | 書き換え後英語クエリで sparse 検索、失敗時劣化 | rewrite 失敗時の劣化パスは確立済み (`app.py:168-171`) | **Missing**: sparse クエリ生成と系統除外ロジック |
| 3.1-3.4 (Blue/Green) | 新スキーマで再構築・検証・切替・ロールバック | orchestrator / AliasAdmin / runbook 完備 | **Constraint A**: `catchup` は旧→新へポイントを**ベクトルごと複製**するため、次元が変わる本件では旧 text_semantic (1152) を新コレクション (1024) にコピーできず**そのままでは使えない**。**Constraint B**: ValidationGate のサンプルベクトル (`reindex_samples.json`) は 1152 次元固定で、新スキーマでは再生成が必要 |
| 3.5 (image_semantic 不変) | 画像ベクトルの流用 | populate は全作品を再パイプライン処理する設計 (画像再ダウンロード + SigLIP2 再推論) | **Unknown**: 再推論 (同一モデルなので同値) で許容か、旧コレクションから scroll して流用するか。シード画像はエミュレータ復元済みで再取得可能 |
| 4.1 (3 系統融合) | 系統ごとに異なるクエリ表現 | `search_multi` は**単一 dense ベクトルを全系統で共用**する前提 (`repository.py:179-218`) | **Constraint**: e5 クエリベクトル (text_semantic 用)・SigLIP2 クエリベクトル (image_semantic 用)・sparse (bm25 用) の**3 種類の異なるクエリ表現**を渡せる API への変更が必須。Phase 1 は同一ベクトル共用で成立していたが本件で前提が崩れる |
| 4.2-4.6 (既存挙動維持) | prefilter / フォールバック / リランカー / 理由表示 / p95<2s | すべて実装済み (`app.py`, `reranker.py`) | **Unknown**: e5 オンライン推論追加後のレイテンシ (SigLIP2 embed_text 呼び出しが e5 呼び出しに置き換わるため増分は限定的見込み) |
| 5.x (評価ゲート) | E2E 計測と記録 | `scripts/eval_search.py` + `eval_metrics.py` 共有化済み | ギャップなし |

## 3. 実装アプローチ選択肢

### 論点 1: e5 のオンライン推論経路

| Option | 内容 | トレードオフ |
|---|---|---|
| A: 既存埋め込みサービスに e5 を同居 | `services/embedding` に第 2 エンコーダ + `/embed/text-e5` (または model パラメータ) を追加 | ✅ サービス数不変・設定変更最小 / ❌ global 単一エンコーダ前提の改修、メモリ同居 (SigLIP2 ~3GB + e5 ~2GB)、起動時間増 |
| B: e5 専用サービスを新設 | `services/embedding_text` (port 8101 等) を新規作成 | ✅ 責務分離・独立再起動・既存サービス無改修 / ❌ サービス +1 (compose・ヘルスチェック・運用対象増) |
| C: ハイブリッド | サービスは A で同居させ、エンコーダ抽象 (`encoder.py` の複数化) だけ新モジュールに分離 | ✅ 運用面は A、コード面は B の分離 / ❌ A とほぼ同じメモリ制約 |

### 論点 2: BM25 sparse の生成方式

| Option | 内容 | トレードオフ |
|---|---|---|
| A: fastembed (`Qdrant/bm25`) | 定石ライブラリ。英語 Snowball ステマー | ✅ 実装最小・Qdrant 公式の組み合わせ / ❌ 依存追加 (fastembed + onnxruntime)。日本語非対応 (本件は英語キャプション+英語タグ+書き換え後英語クエリなので要件上は問題なし) |
| B: 自前 BM25 (コーパス統計) | 380 件のキャプションから IDF を自前計算 | ✅ 依存ゼロ / ❌ IDF 更新運用 (新規インジェストごとに陳腐化)、検索側と統計共有が必要で複雑 |
| C: BGE-M3 lexical weights | 多言語 sparse | ✅ 形態素解析不要で日本語も拾える / ❌ モデル常駐 (2.2GB) が BM25 の代替としては過剰、e5 と二重ホスト |

### 論点 3: search_multi の多表現クエリ対応

| Option | 内容 | トレードオフ |
|---|---|---|
| A: `search_multi` を「系統名 → クエリ表現」の dict を受ける形に拡張 | 既存メソッドのシグネチャ変更 (呼び出し元は search app のみ) | ✅ 1 RPC (`query_batch_points`) 維持・変更局所 / ❌ Repository のテスト改修 |
| B: Qdrant ネイティブ hybrid (prefetch + FusionQuery RRF) へ移行 | 融合を Qdrant 側に寄せる | ✅ RPC 1 回で融合まで完結・計画ドキュメントの「定石」 / ❌ アプリ側 `fuse_rrf` (重複時スコア保持などリランカー連携仕様) を捨てることになり、Phase 1 で検証済みの挙動が変わる。`score_threshold` 等の将来要件 (Phase 3) は prefetch 段に掛ける必要がありどちらでも対応可 |

### 論点 4: catchup の扱い (Blue/Green 中の差分反映)

| Option | 内容 | トレードオフ |
|---|---|---|
| A: catchup をスキーマ変換対応に改修 | payload は複製、ベクトルは新経路で再生成 | ✅ runbook の運用継続 / ❌ 改修コスト中 |
| B: 再インデックス中はインジェスト凍結 (catchup 不使用) | 380 件・数分〜数十分の構築なら凍結で十分 | ✅ 改修ゼロ・現実的 / ❌ runbook のシナリオから catchup が一時的に使えない旨の明記が必要 |

## 4. 工数・リスク評価

| 作業塊 | Effort | Risk | 根拠 |
|---|---|---|---|
| Qdrant スキーマ拡張 (per-vector 次元 + sparse) | S-M | Medium | `ensure_collection` と Settings の変更は小さいが、`vector_dim` 共用前提が repository/validation/テストに波及 |
| e5 オンライン推論経路 | M | Medium | eval で MPS 動作実績ありだが、サービス常駐・メモリ同居・レイテンシは未計測 |
| BM25 生成 + 検索 | M | Medium | fastembed 採用なら実装は小さいが新依存・sparse は本リポジトリ初 |
| search_multi 多表現対応 + 3 系統融合 | S-M | Low-Medium | `fuse_rrf` は N 系統対応済み。Repository API 変更は局所 |
| Blue/Green 再インデックス実行 | S | Medium | 基盤は完備。catchup 非互換と ValidationGate サンプル再生成が罠 |
| E2E 計測・重み再調整 | S | Low | 評価基盤完備 |
| **合計** | **L (1-2 週間)** | **Medium** | 複数コンポーネント横断だが、各部に確立パターンあり |

## 5. 設計フェーズへの推奨事項

- **推奨方向**: 論点 1 は A または C (サービス同居。380 件規模・ローカル運用でサービス分割は過剰)、論点 2 は A (fastembed)、論点 3 は A (アプリ側 RRF 維持。Phase 1 検証済み挙動とリランカー連携を保全)、論点 4 は B (凍結運用)。いずれも設計フェーズで確定
- **Research Needed**:
  1. fastembed の BM25 実装 (`Qdrant/bm25`) の API・依存サイズ・Python 3.14/3.11 対応
  2. e5 常駐時のメモリ実測と検索レイテンシ (クエリ 1 文の embed 時間、MPS)
  3. Qdrant sparse vector の検索 API (`query_batch_points` での sparse + dense 混在) とフィルタ併用
  4. `reindex_samples.json` の新スキーマ用再生成手順 (1024 次元サンプルベクトル + sparse サンプル)
  5. sentence-transformers をサービスコンテナに載せる場合のイメージサイズ影響 (現在は `eval` extra に隔離)
- **要件側へのフィードバック**: なし (Req 3.5 の image_semantic 流用/再生成は設計判断として両論併記済み)
