# Requirements Document

## Project Description (Input)
Phase2本実装 — docs/search-quality-improvement.md の Phase 2「再インデックスを伴う本命の改善」: オフライン比較 (caption-embedding-offline-eval) で採用が確定した multilingual-e5-large へ `text_semantic` を置き換え、BM25 sparse ベクトル (英語キャプション + タグ) を追加して Blue/Green 再インデックスし、検索 API を 3 系統 RRF 融合 (text_semantic + image_semantic + bm25) に切り替える。E2E 計測のゲートは Phase 1 の tag_miss nDCG@10 = 0.284 超え。

## Introduction

検索品質改善計画 ([docs/search-quality-improvement.md](../../../docs/search-quality-improvement.md)) の Phase 2 本実装。オフライン比較 (`caption-embedding-offline-eval`、tag_miss nDCG@10: e5 単系統 0.497 vs 現行 0.109) で確定した採用構成を本番検索経路に適用する。具体的には:

- キャプション照合ベクトル `text_semantic` を SigLIP2 から **multilingual-e5-large** (1024 次元、`query: ` / `passage: ` プレフィックス) に置き換える
- **BM25 sparse ベクトル** (英語キャプション + 英語正規化タグの字句一致チャネル) を追加する
- 既存の Blue/Green 再インデックス基盤でゼロダウンタイム切り替えを行う
- 検索 API を 2 系統 RRF 融合 (Phase 1) から **3 系統 RRF 融合** (text_semantic + image_semantic + bm25) に拡張する

ゲートは E2E 計測 (検索 API 経由、`scripts/eval_search.py`) で tag_miss nDCG@10 > 0.284 (Phase 1 値)、かつ tag_hit の悪化なし。

## Requirements

### Requirement 1: キャプション埋め込みの multilingual-e5-large への置き換え

**Objective:** As a 検索品質改善の担当者, I want キャプション照合ベクトル `text_semantic` を採用確定モデル (multilingual-e5-large) で生成する仕組み, so that オフライン比較で実証された改善幅 (tag_miss nDCG@10 0.109 → 0.497 相当) を本番検索に反映できる

#### Acceptance Criteria
1. The インジェスションパイプライン shall `text_semantic` ベクトルを multilingual-e5-large による英語キャプションの埋め込み (1024 次元) として生成する
2. The インジェスションパイプライン shall 文書側の埋め込み入力に `passage: ` プレフィックスを付与する
3. The 検索サービス shall クエリ側の埋め込み入力に `query: ` プレフィックスを付与した multilingual-e5-large 埋め込みで `text_semantic` を検索する
4. The 埋め込み生成処理 shall モデル推論をローカル環境で実行し、外部 API 課金を発生させない
5. The システム shall モデル識別子・プレフィックス・次元数をハードコードせず設定として外部化する
6. While 新スキーマのコレクションが稼働中, when 新規作品がインジェストされた場合, the インジェスションパイプライン shall 検索と同一構成 (同一モデル・同一プレフィックス) で `text_semantic` を生成する

### Requirement 2: BM25 sparse ベクトルの追加 (字句一致チャネル)

**Objective:** As a 検索品質改善の担当者, I want 英語キャプションとタグへの字句一致チャネル (BM25 sparse), so that 固有名詞・具体語のマッチを埋め込み類似度とは独立に拾える

#### Acceptance Criteria
1. The インジェスションパイプライン shall 英語キャプションおよび英語正規化タグ (motif/mood/style 等) から BM25 sparse ベクトルを生成しインデックスに保存する
2. The 検索サービス shall 書き換え後の英語クエリを用いて BM25 sparse 検索を実行する (日本語形態素解析へ依存しない)
3. If クエリ書き換えが失敗した場合, the 検索サービス shall BM25 系統を除外または元クエリで実行し、残る系統で検索を継続する (検索全体を失敗させない)
4. The システム shall BM25 のトークナイズ方式・対象フィールドを設定として外部化する

### Requirement 3: Blue/Green 再インデックスによるゼロダウンタイム移行

**Objective:** As a 運用担当者, I want 新スキーマ (e5 text_semantic + bm25 sparse) への移行を既存の Blue/Green 再インデックス基盤で行うこと, so that 検索サービスを停止せず、問題時に即ロールバックできる

#### Acceptance Criteria
1. The 再インデックス処理 shall 新スキーマのコレクションを別名で構築し、エイリアス切り替えで公開する (既存 runbook のゼロダウンタイム手順に従う)
2. While 再インデックス実行中, the 検索サービス shall 現行コレクションでの検索応答を継続する
3. When 新コレクションの構築が完了した場合, the 再インデックス処理 shall ValidationGate (サンプルクエリ検証) を通過した場合のみエイリアスを切り替える
4. If 切り替え後に品質・動作の問題が検出された場合, the 運用担当者 shall エイリアスを旧コレクションへ戻すことで即時ロールバックできる
5. The 再インデックス処理 shall `image_semantic` (SigLIP2 画像埋め込み) を再計算せず流用または同一値で再生成し、画像側の検索品質を変えない

### Requirement 4: 検索 API の 3 系統 RRF 融合への拡張

**Objective:** As a 検索ユーザー, I want キャプション意味照合 (e5)・画像クロスモーダル照合 (SigLIP2)・字句一致 (BM25) を融合した検索結果, so that 雰囲気クエリでも具体語クエリでも関連性の高い結果が返る

#### Acceptance Criteria
1. The 検索サービス shall `text_semantic` (e5)・`image_semantic` (SigLIP2)・`bm25` (sparse) の 3 系統を RRF で融合した結果を返す
2. The 検索サービス shall 既存のタグ prefilter (motif/color) を各系統の検索に併用する (フィルタ 0 件時のベクトル検索フォールバックを含む既存挙動を維持)
3. If いずれかの系統が利用不可 (埋め込みサービス停止等) の場合, the 検索サービス shall 残る系統で検索を継続し、エラーで応答を失敗させない
4. The 検索サービス shall RRF 融合後の結果に既存のルールベースリランカーを適用し、その重みを設定で調整できる
5. The 検索サービス shall 検索応答のレイテンシを Phase 1 同等の水準 (書き換え込み p95 < 2s 目標) に維持する
6. The 検索サービス shall ヒット理由表示に必要な情報 (どの系統・フィルタでヒットしたか) を応答に含める既存機能を維持する

### Requirement 5: 評価ゲートと結果記録

**Objective:** As a 検索品質改善の担当者, I want 移行前後の E2E 計測とゲート判定の記録, so that Phase 2 の効果を定量確認し、Phase 3 (該当なし判定) に進む根拠を残せる

#### Acceptance Criteria
1. When 3 系統融合への切り替えが完了した場合, the 評価プロセス shall 既存評価セット (`config/eval_queries.json`) で E2E 計測 (`scripts/eval_search.py`) を実行する
2. The 評価プロセス shall ゲート判定を tag_miss nDCG@10 > 0.284 (Phase 1 値) かつ tag_hit nDCG@10 の悪化なしとする
3. If ゲートを通過しない場合, the 検索品質改善プロセス shall エイリアスを切り替えず (または旧構成に戻し) 原因分析を行う (計画のゲート運用に従う)
4. The 担当者 shall 計測結果を `docs/eval-results/` 配下に JSON で保存し、判定サマリを計画ドキュメントに記録する
5. The 評価プロセス shall リランカー重みの再調整を行った場合、調整前後の計測値を併記する
