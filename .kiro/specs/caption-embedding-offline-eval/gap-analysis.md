# Gap Analysis: caption-embedding-offline-eval

分析日: 2026-06-11

## 1. 現状調査 (Current State)

### 再利用可能な既存資産

| 資産 | パス | 関連要件 | 状態 |
|---|---|---|---|
| 評価セット (34 クエリ, relevant_ids 付き) | `config/eval_queries.json` | Req 3 | ✅ そのまま使える |
| 指標計算 (P@k / capped R@k / nDCG@k) + グループ集計 | `scripts/eval_search.py:40-72` | Req 3 | ✅ 関数は流用可能。ただし検索経路が API 経由 (後述) |
| 評価セット生成 (正解集合の決定論的 materialize) | `scripts/build_eval_set.py` | Req 5-4 | ✅ 正解集合は既存ファイルを共有 |
| 結果保存形式 (`docs/eval-results/<label>.json`, `_meta` + summary + per_query) | `scripts/eval_search.py:120-140` | Req 5-1 | ✅ 形式系統を踏襲可能 |
| SigLIP2 埋め込みクライアント (HTTP) | `shared/clients/embedding.py` | Req 1-4 (ベースライン) | ✅ 現行構成の計測に使える |
| VLM クライアント (LM Studio OpenAI 互換, 画像→キャプション抽出) | `shared/clients/vlm.py` | Req 2 | ⚠️ 英語キャプション専用プロンプト。日本語生成には拡張が必要 |
| 英語キャプション (インデックス済みペイロード) | Qdrant `artworks_current` の `caption` | Req 1 (A 案) | ✅ Qdrant scroll で取得可能 (`build_eval_set.py` に取得パターンあり) |
| 画像取得経路 (AIC IIIF URL) | `services/ingestion/aic_seeder.py:202` | Req 2 (VLM 再抽出する場合) | ✅ 画像 ID から URL 構築可能 |
| 設定の外部化パターン | `shared/config.py` (pydantic-settings) | Req 1-3 | ✅ 既存パターンに従う |

### 既存アーキテクチャからの制約

- **評価スクリプトはコンテナ外 (`.venv`) で実行する慣例** (`scripts/` 配下、`#!/usr/bin/env python3` + localhost 直叩き)。本フィーチャーも同様にホスト実行が自然
- 重い推論はオフライン処理に限定する方針 (steering/tech.md) — 評価用の埋め込み推論はこの方針と整合
- 新規埋め込みモデルの依存は本体 `dependencies` ではなく optional-dependencies (`embedding` extra に torch/transformers が既にある) に置くのが既存流儀

## 2. 要件実現性分析 (Requirement-to-Asset Map)

| 要件 | 既存資産 | ギャップ | タグ |
|---|---|---|---|
| Req 1: 評価構成の定義 (e5 / BGE-M3 / Ruri + プレフィックス) | なし | 候補モデルのローカル推論手段が未導入。sentence-transformers 等の依存追加が必要 | **Missing** |
| Req 1-4: 現行 SigLIP2 ベースライン | `shared/clients/embedding.py` | ⚠️ 既存 baseline.json は**検索 API 全体** (パーサ・フィルタ・融合込み) の計測。単系統比較プロトコルでは SigLIP2 も同条件で再計測が必要 | **Constraint** |
| Req 2: 日本語キャプション生成 | `shared/clients/vlm.py` (英語専用) | 日本語生成の手段が 2 通りあり未決定: (a) VLM で画像から再抽出 / (b) LLM で英語キャプションを翻訳。Phase 2 本実装との整合は (a) が高い | **Unknown (設計判断)** |
| Req 2-2: 失敗分のみ再実行 | `services/ingestion/batch.py` に類似パターンの可能性 | 評価用スクリプトとしては新規実装 (チェックポイントファイル) | Missing (小) |
| Req 3-3: 単系統 (融合なし) 計測 | `eval_search.py` は API 経由のため**単系統分離ができない** | 新しい評価経路が必要: キャプション・クエリを直接埋め込み、380 件相手にブルートフォース類似度計算 (numpy で十分) or 一時 Qdrant コレクション | **Missing (中核)** |
| Req 3-4: 本番無影響 | — | インメモリ計算なら Qdrant 書き込みゼロで自明に満たせる。一時コレクション方式は命名・削除管理が必要 | Constraint |
| Req 3-6: 書き換えクエリとの組み合わせ | `services/search/query_rewriter.py` (Phase 1 導入済み) | スクリプトから QueryRewriter を直接 import して再利用可能 | ✅ ほぼ流用 |
| Req 4: 比較判定 | phase1-summary.md の判定フォーマット | レポートは手動作成 (Markdown)。判定基準は要件で明確 | ✅ |
| Req 5: 記録・再現性 | `eval_search.py` の JSON 形式 | `_meta` にモデル識別子等のフィールド追加 | ✅ 小改修 |

### 複雑性シグナル

- アルゴリズム的には単純 (埋め込み + コサイン類似度 + 既存指標)。複雑性の中心は**モデルごとの推論セットアップと公平な比較プロトコルの設計**
- 外部統合: HuggingFace からのモデルダウンロード (初回のみ)、LM Studio (日本語キャプション生成時)

## 3. 実装アプローチ選択肢

### Option A: `eval_search.py` を拡張 (単系統モードを追加)

- `--mode caption-only --model <id>` のようなフラグで API 経由/直接埋め込みを切り替え
- ✅ 評価ロジック・出力形式が 1 ファイルに集約
- ❌ 「API を叩く軽量スクリプト」に torch 依存と複数モデルのロード処理が混入し、責務が崩れる
- ❌ API 経由計測 (回帰確認用) との依存関係が逆転する恐れ

### Option B: 新規スクリプト群 (推奨候補)

- `scripts/eval_caption_embedding.py` — 構成定義 (モデル × キャプション言語 × プレフィックス) を受け取り、単系統ブルートフォース評価を実行
- `scripts/build_japanese_captions.py` — 日本語キャプション生成 (チェックポイント付き)、出力は `config/` or `docs/eval-results/` 配下の JSON
- 指標関数は `eval_search.py` から抽出して共有 (例: `scripts/eval_metrics.py` または scripts 内 import)
- ✅ 既存スクリプトに無変更 (回帰リスクゼロ)、評価専用という要件のスコープと一致
- ✅ インメモリ計算で Req 3-4 (本番無影響) が構造的に保証される
- ❌ ファイル数が増える、指標関数の抽出リファクタが必要

### Option C: 一時 Qdrant コレクション方式

- 候補モデルごとに評価用コレクション (`eval_e5_v1` 等) を作成して検索 API に近い経路で計測
- ✅ Phase 2 本実装 (実際の Qdrant 検索) との挙動差が小さい
- ❌ 380 件のブルートフォースで十分な規模に対して過剰。本番 Qdrant インスタンスへの書き込みが発生し Req 2-3 / 3-4 と緊張関係
- ❌ コレクション管理 (命名・削除) の付帯コードが必要

## 4. 工数・リスク評価

| 項目 | 評価 | 根拠 |
|---|---|---|
| 工数 | **M (3-7 日)** | コード自体は小規模だが、3 モデルのセットアップ検証 + 日本語キャプション 380 件の生成・品質確認 + 比較プロトコル設計が含まれる |
| リスク | **Medium** | 既知技術の組み合わせだが、Apple Silicon (MPS) での各モデル動作と日本語キャプション品質が未検証 |

## 5. 設計フェーズへの推奨事項

**推奨アプローチ: Option B** (新規スクリプト群 + インメモリ・ブルートフォース評価)。理由: 評価専用フィーチャーであり本番経路への影響をゼロにできる構造が要件 (Req 2-3, 2-4, 3-4) と最も整合する。

### 設計フェーズで決めるべき事項

1. **日本語キャプションの生成方式**: (a) VLM 画像再抽出 (Phase 2 本実装と同じ経路、ただし phase1-summary 記載の「thinking + json_schema でキャプション汚染」問題への対処が必要) vs (b) 英語キャプションの LLM 翻訳 (軽量だが Phase 2 実態との乖離リスク)
2. **ベースライン再計測のプロトコル**: SigLIP2 単系統を同一条件 (同じブルートフォース経路) で測り直し、既存 baseline.json との数値の違いを明記する
3. **クエリ書き換え併用の扱い** (Req 3-6): 全構成 × {書き換えあり/なし} のマトリクス計測か、勝者構成のみ追加計測か

### Research Needed (設計フェーズで調査)

- Ruri v3 (cl-nagoya/ruri-v3-310m) の sentence-transformers での正確な使用法 (プレフィックス、必要バージョン)
- BGE-M3 の dense ベクトルのみを sentence-transformers / FlagEmbedding どちらで出すか (sparse は本スペック対象外)
- multilingual-e5-large / BGE-M3 / Ruri v3 の MPS (Apple Silicon) 動作とメモリ要件
- 日本語キャプション生成プロンプト設計 (VLM 再抽出の場合): qwen3.5-35b-a3b の thinking と JSON 出力の干渉回避
