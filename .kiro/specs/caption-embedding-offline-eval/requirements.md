# Requirements Document

## Project Description (Input)
Phase 2 の入口である「①(A) e5/BGE-M3 vs ①(B) Ruri のオフライン比較」

## Introduction

検索品質改善計画 ([docs/search-quality-improvement.md](../../../docs/search-quality-improvement.md)) の Phase 2 では、キャプション照合用ベクトル `text_semantic` を SigLIP2 から専用テキスト埋め込みモデルに置き換える。本スペックはその入口として、置き換え候補 2 系統:

- **(A)**: 既存の英語キャプション × 多言語テキスト埋め込みモデル (multilingual-e5-large / BGE-M3) によるクロスリンガル照合
- **(B)**: 新規生成する日本語キャプション × 日本語特化モデル (Ruri v3) による日日照合

を、既存の評価セット (34 クエリ) でオフライン比較し、Phase 2 本実装 (再インデックス) で採用するモデル構成を確定することを目的とする。本番インデックス・検索 API には一切変更を加えない、評価専用のフィーチャーである。

## Requirements

### Requirement 1: 評価対象構成の定義と管理

**Objective:** As a 検索品質改善の担当者, I want 比較対象のキャプション埋め込み構成 (モデル × キャプション言語) を定義・管理できる仕組み, so that 公平で再現可能な条件で候補モデルを比較できる

#### Acceptance Criteria
1. The 評価ハーネス shall 最低限 (A) multilingual-e5-large × 英語キャプション、(A') BGE-M3 × 英語キャプション、(B) Ruri v3 × 日本語キャプション の 3 構成を評価対象として扱える
2. Where 候補モデルが入力プレフィックスを必須とする (例: Ruri v3 の「検索クエリ: 」「検索文書: 」、e5 の「query: 」「passage: 」), the 評価ハーネス shall クエリ側・文書側それぞれに規定のプレフィックスを付与する
3. The 評価ハーネス shall モデル名・キャプション言語・プレフィックス等の構成情報をハードコードせず設定として外部化する
4. The 評価ハーネス shall 比較基準として現行構成 (SigLIP2 text_semantic) の計測値を併記できる

### Requirement 2: 日本語キャプションの準備 ((B) 案の前提データ)

**Objective:** As a 検索品質改善の担当者, I want 評価対象コレクションの全作品に対する日本語キャプション, so that Ruri v3 による日日照合の評価が成立する

#### Acceptance Criteria
1. The キャプション生成処理 shall 評価対象コレクションの全作品に対して日本語キャプションを生成する
2. If 一部の作品で日本語キャプション生成が失敗した場合, the キャプション生成処理 shall 失敗した作品 ID を記録し、再実行時に失敗分のみ再生成できる
3. The キャプション生成処理 shall 生成した日本語キャプションを本番インデックス (Qdrant コレクション) に書き込まず、評価用データとしてファイルに保存する
4. The キャプション生成処理 shall 既存の英語キャプションおよび本番インデックスのペイロードを変更しない
5. The キャプション生成処理 shall モデル推論をローカル環境で実行し、外部 API 課金を発生させない

### Requirement 3: オフライン評価の実行

**Objective:** As a 検索品質改善の担当者, I want 既存評価セットを用いて各構成のキャプション照合精度を計測できる仕組み, so that 埋め込みモデルの品質差を定量的に比較できる

#### Acceptance Criteria
1. The 評価ハーネス shall 既存評価セット (`config/eval_queries.json`、34 クエリ) を入力として precision@k / recall@k / nDCG@k (k=10 デフォルト) を計測する
2. The 評価ハーネス shall overall / tag_hit / tag_miss のグループ別に指標を集計する
3. The 評価ハーネス shall キャプション照合の単系統 (text_semantic 相当のみ、RRF 融合なし) で計測し、埋め込みモデル間の品質差を融合の影響から分離して比較できる
4. The 評価ハーネス shall 本番コレクションおよび稼働中の検索 API の動作に影響を与えずに評価を実行する
5. The 評価ハーネス shall 埋め込み推論をローカル環境で実行し、外部 API 課金を発生させない
6. Where クエリ書き換え (Phase 1 導入済み) との組み合わせ評価が指定された場合, the 評価ハーネス shall 書き換え後クエリを用いた計測も実行できる

### Requirement 4: 比較判定 (採用ゲート)

**Objective:** As a 検索品質改善の担当者, I want 明確な基準による勝者判定, so that Phase 2 本実装で採用するモデル構成を確定できる

#### Acceptance Criteria
1. When 全構成の計測が完了した場合, the 比較レポート shall 主指標を tag_miss nDCG@10 として構成を順位付けする
2. The 比較レポート shall 副指標として tag_hit / overall の nDCG@10 を併記し、現行構成からの悪化有無を明示する
3. If いずれの候補構成も現行構成 (SigLIP2 text_semantic 単系統) の tag_miss nDCG@10 を上回らない場合, the 検索品質改善プロセス shall Phase 2 本実装に進まず原因分析を行う (計画のゲート運用に従う)
4. The 比較レポート shall 採用判定とその根拠を記録する

### Requirement 5: 結果の記録と再現性

**Objective:** As a 検索品質改善の担当者, I want 評価条件と結果の永続的な記録, so that 後から判定根拠を検証でき、同一条件で再計測できる

#### Acceptance Criteria
1. The 評価ハーネス shall 各構成の計測結果を既存の評価結果と同じ形式系統で `docs/eval-results/` 配下に JSON として保存する
2. The 評価ハーネス shall 評価条件 (モデル識別子、キャプション言語、プレフィックス、k 値、対象コレクション、クエリ書き換えの有無) を結果ファイルに記録する
3. The 担当者 shall 比較サマリ (順位、ゲート判定、採用構成、根拠) を `docs/eval-results/` 配下に Markdown で記録する
4. When 同一の構成・評価セット・対象データで再実行された場合, the 評価ハーネス shall 同一の正解集合に基づいて指標を算出する
