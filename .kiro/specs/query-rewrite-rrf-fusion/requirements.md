# Requirements Document

## Project Description (Input)
Phase 1(LLM クエリ書き換え + image_semantic の RRF 融合)

検索品質改善計画 (docs/search-quality-improvement.md) の Phase 1。
日本語クエリを LLM (LM Studio) で英語キャプション風記述に書き換え、
既存の text_semantic に加えて未使用の image_semantic (SigLIP2 画像埋め込み)
も検索に参加させ、Qdrant Query API の RRF 融合で統合する。
再インデックス不要のクイックウィン。評価は scripts/eval_search.py
(ベースライン: tag_miss nDCG@10 = 0.109) で行う。

## Introduction

本機能は、タグフィルタがヒットしないクエリ (tag_miss) における検索品質の低さ
(ベースライン nDCG@10 = 0.109) を改善する。根本原因は (1) 日本語クエリと英語
キャプションを SigLIP2 テキストエンコーダの text-text 類似度で照合している点、
(2) SigLIP2 が本来得意とするテキスト→画像のクロスモーダル検索 (image_semantic)
が未使用である点にある。本フェーズでは再インデックスを行わず、オンライン検索
パスの改善のみで対処する: LLM による日本語→英語クエリ書き換えと、text_semantic
/ image_semantic の 2 系統ベクトル検索の RRF (Reciprocal Rank Fusion) 統合。

## Requirements

### Requirement 1: LLM クエリ書き換え
**Objective:** As a 検索ユーザー, I want 日本語クエリがインデックス側のキャプション語彙 (英語) に寄せて解釈されること, so that 雰囲気・様式などタグにない表現でも関連作品に到達できる

#### Acceptance Criteria
1. When 検索リクエストを受信した, the Search Service shall クエリを LLM (LM Studio 互換 API) に渡し、インデックス済みキャプションと同様の文体の英語記述へ書き換える
2. The Query Rewriter shall 書き換え結果として英語記述テキストを返し、元クエリの検索意図 (モチーフ・雰囲気・様式・色) を保持する
3. If LLM への接続失敗・タイムアウト・不正応答が発生した, the Search Service shall 元クエリのままベクトル検索を継続する (検索リクエスト自体を失敗させない)
4. When 書き換えタイムアウト設定値を超過した, the Search Service shall 書き換えを中断し元クエリで検索を継続する
5. The Search Service shall 書き換え前後のクエリを構造化ログに記録する
6. Where 書き換えが実行された, the Search Service shall レスポンスの parsed_query に書き換え後クエリを含める (デバッグ・評価のため)

### Requirement 2: text_semantic / image_semantic の 2 系統検索と RRF 融合
**Objective:** As a 検索ユーザー, I want クエリがキャプション照合と画像照合の両方で検索されること, so that キャプションに表れない視覚的特徴でも作品が見つかる

#### Acceptance Criteria
1. When ベクトル検索を実行する, the Qdrant Repository shall 同一クエリ埋め込みで text_semantic と image_semantic の両 named vector を検索する
2. The Qdrant Repository shall 2 系統の検索結果を RRF (Reciprocal Rank Fusion) で単一のランキングに統合する
3. While タグフィルタ (motif_tags / color_tags) が抽出されている, the Qdrant Repository shall 両系統の検索に同一の prefilter を適用する
4. If フィルタ適用後の融合結果が 0 件である, the Search Service shall フィルタなしの融合検索にフォールバックする (既存挙動の維持)
5. The Search Service shall 融合後の上位 limit 件を既存リランカーに渡す

### Requirement 3: 既存検索機能との互換性
**Objective:** As a 既存クライアント (検索 UI), I want API の互換性が維持されること, so that クライアント側の変更なしに品質改善の恩恵を受けられる

#### Acceptance Criteria
1. The Search Service shall POST /api/artworks/search のリクエスト/レスポンススキーマの後方互換を維持する (フィールド削除・型変更をしない)
2. The Search Service shall 既存のクエリ分解 (色・モチーフ抽出、明るさブースト、質感ヒント) を引き続き実行する
3. The Search Service shall 既存のルールベースリランキングと match_reasons 生成を融合後の結果に対して実行する
4. The Search Service shall 本機能の追加にあたり再インデックス (コレクション再作成・ベクトル再生成) を必要としない

### Requirement 4: 検索品質の評価ゲート
**Objective:** As a 開発者, I want 改善効果が評価セットで定量検証されること, so that 体感ではなく計測に基づいてリリース判断できる

#### Acceptance Criteria
1. When 実装が完了した, the 開発プロセス shall scripts/eval_search.py による計測を実施し docs/eval-results/ に記録する
2. The 実装 shall tag_miss グループの nDCG@10 をベースライン (0.109) より改善する
3. The 実装 shall tag_hit グループの nDCG@10 をベースライン (0.779) から悪化させない (許容低下幅は 0.02 以内)
4. If 評価ゲートを満たさない, the 開発プロセス shall 原因分析を行い、修正なしに次フェーズへ進まない

### Requirement 5: 障害時の劣化動作と運用性
**Objective:** As a 運用者, I want LLM 依存が増えても検索可用性が維持されること, so that LM Studio 停止時にも検索サービスを提供し続けられる

#### Acceptance Criteria
1. While LM Studio が利用不可である, the Search Service shall 書き換えなしの検索を継続して提供する
2. The Search Service shall LLM 書き換えの成否・所要時間を構造化ログに記録する
3. The Search Service shall 書き換え用 LLM のエンドポイント・モデル名・タイムアウトを環境変数で設定可能にする
4. The Search Service shall /readyz の判定に LLM の死活を含めない (LLM はオプショナル依存)
