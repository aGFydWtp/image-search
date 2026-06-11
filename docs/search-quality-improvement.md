# 検索品質改善調査: コサイン類似度フォールバック時の結果が微妙な問題

調査日: 2026-06-10

## 課題

自然言語クエリでキーワード(タグ)がヒットしない場合、コサイン類似度のみで「雰囲気が近い」結果を返すが、その品質が低い。本ドキュメントは現状実装の分析と、改善アプローチの調査結果をまとめたもの。

## 現状アーキテクチャの確認

| 項目 | 実装状況 |
|------|---------|
| 埋め込みモデル | `google/siglip2-so400m-patch14-384` (1152次元, COSINE) |
| ベクトルDB | Qdrant。named vectors: `image_semantic` (画像) + `text_semantic` (英語キャプション) |
| キャプション生成 | Qwen2.5-VL (LM Studio) が英語キャプション + タグ候補を生成 |
| 検索経路 | 日本語クエリ → SigLIP2 テキスト埋め込み → **`text_semantic` のみ**に対するベクトル検索 (`shared/qdrant/repository.py:170`) |
| ハイブリッド検索 (BM25/sparse) | なし |
| スコア閾値 / 「該当なし」判定 | なし。常に limit 件 (デフォルト 24) 返却 (`services/search/app.py:165-169`) |
| クエリ前処理 | ルールベースのみ (`services/search/query_parser.py`)。色・モチーフ抽出、質感ヒント追加。LLM 書き換えなし |
| リランキング | ルールベースの重み付け合成 (`services/search/reranker.py`): vector 0.65 + motif 0.15 + color 0.10 + brightness 0.05 + freeform 0.05 |

## 根本原因の分析

結果が微妙になる主因は、モデル選定ではなく**検索経路の設計**にある。

### 1. SigLIP 系テキストエンコーダで text-text 照合をしている(最大の問題)

現在の検索は「日本語クエリの SigLIP2 テキスト埋め込み」を「英語キャプションの SigLIP2 テキスト埋め込み」に当てている。これは二重に不利:

- **CLIP/SigLIP 系のテキストエンコーダは画像とのアラインメント専用に学習されており、テキスト同士の類似度・検索タスクでは専用テキスト埋め込みモデルに大きく劣る**。Jina CLIP 論文 ([arXiv:2405.20204](https://arxiv.org/abs/2405.20204)) はまさにこの弱点を動機としており、CLIP 系比でテキスト検索 約 +22% を報告(裏返せば素の CLIP 系はそれだけ弱い)。
- CLIP のテキスト表現はクロスモーダルでは bag-of-words 的に振る舞い、語順や属性の結び付きをほぼ弁別できない ([arXiv:2502.03566](https://arxiv.org/abs/2502.03566))。
- modality gap により各モダリティの埋め込みは狭い cone に集中し、**同一モダリティ内のコサイン類似度は全体に高く飽和**してスコアの分離が悪い ([Mind the Gap, arXiv:2203.02053](https://arxiv.org/abs/2203.02053))。「なんとなく近い」ものが上位に来やすい構造的理由。

### 2. 日本語クエリ vs 英語キャプションのクロスリンガル照合

SigLIP2 は多言語対応を謳うが学習データの 90% は英語 ([SigLIP2 論文 arXiv:2502.14786](https://arxiv.org/abs/2502.14786))。日本語の実地検証では旧 `siglip-base-multilingual` に劣ったという報告もある ([オージス総研の検証](https://www.ogis-ri.co.jp/otc/hiroba/technical/multimodal-image-search/part1.html))。

### 3. `image_semantic` が検索で未使用

SigLIP2 が本来得意とする「テキスト→画像」のクロスモーダル検索用ベクトルはインデックスに保存済み (`services/ingestion/pipeline.py`) なのに、検索時に使われていない。

### 4. スコア閾値・「該当なし」判定がない

無関連でも常に limit 件返る設計のため、タグが外れたときの低品質結果がそのままユーザーに見える。

## 改善提案(優先度順)

### ① キャプション照合を専用テキスト埋め込みモデルに置き換える(効果最大)

`text_semantic` を SigLIP2 ではなく多言語テキスト埋め込みモデルで作り直す。

| 案 | 構成 | 特徴 |
|----|------|------|
| A | 英語キャプションのまま **multilingual-e5-large** または **BGE-M3** でクロスリンガル照合 | 変更が小さい。e5 は 100 言語対応でクロスリンガル耐性が高い。BGE-M3 は dense + sparse + ColBERT を 1 モデルで出せる |
| B | VLM に日本語キャプションも生成させ、日本語特化の **Ruri v3** ([cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m)) で日日照合 | 精度ポテンシャル最大。JMTEB Retrieval 81.89 (multilingual-e5-large は 70.98)。ただし Ruri はクロスリンガルが弱いため日本語キャプション必須 |

注意: Ruri v3 は prefix (「検索クエリ: 」「検索文書: 」) が必須。

### ② `image_semantic` を検索に参加させ、ハイブリッド検索 + RRF 融合

Qdrant 1.10+ の Query API (`prefetch` + `FusionQuery(fusion=RRF)`) で複数系統を融合するのが定石 ([Qdrant: Hybrid Search Revamped](https://qdrant.tech/articles/hybrid-search/) / [Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/))。

- 融合する 3 系統:
  1. `text_semantic` (①の新テキスト埋め込み) — キャプション意味照合
  2. `image_semantic` (SigLIP2) — クエリ→画像のクロスモーダル照合(未使用資産の活用)
  3. `bm25` (sparse vector) — キャプション・タグの字句一致
- RRF は順位ベースの融合なので、コサイン(有界)と BM25(非有界)のスコアスケール差を吸収できる。
- 既存のタグ prefilter は `prefetch` 内の `filter` としてそのまま併用可能。
- **日本語 BM25 の注意**: fastembed の `Qdrant/bm25` は Snowball ステマー依存で日本語非対応。日本語テキストに当てるなら MeCab/Sudachi での形態素解析が必要。英語キャプション相手なら③の書き換え後英語クエリを使えば回避できる。
- 日本語クエリ→画像のクロスモーダル精度を上げたい場合は mSigLIP や [jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2) (89 言語対応) への置き換えも選択肢。

#### ①(B) と ② の組み合わせに関する補足(競合の有無)

①(B)(日本語キャプション + Ruri)と上記の日本語 BM25 の注意点は**競合しない**。①は dense ベクトル (`text_semantic`)、②の注意点は sparse ベクトル (BM25) という別チャネルの話であり、埋め込みモデルは自前のトークナイザを持つため Ruri 側に形態素解析は不要。

ただし依存関係が 1 つある。「英語キャプション相手なら③の書き換え後英語クエリで回避可能」という逃げ道は、**英語キャプションが存在し続けることが前提**:

| ①(B) 採用時の構成 | BM25 チャネルの扱い |
|---|---|
| VLM に英語・日本語の両キャプションを生成させる(英語版を捨てない) | BM25 は英語キャプション + 英語タグに当て、③の英語クエリで検索。形態素解析不要。競合なし |
| 日本語キャプションのみに全面移行する | キャプションへの BM25 には MeCab/Sudachi が必須になり、③による回避は使えない(唯一の競合しうる組み合わせ) |

なお `motif_tags` 等のタグ類は taxonomy で英語に正規化されているため、キャプションの言語に関わらずタグへの字句一致は英語のまま成立する。また、形態素解析自体を避けたい場合は **BGE-M3 の sparse 出力 (lexical weights) を fastembed BM25 の代わりに使う**手がある(多言語対応・自前トークナイザ)。「Ruri (dense) + BGE-M3 (sparse のみ)」という併用も可能。

### ③ LLM クエリ書き換え(実装コスト最小)

検索前に LLM (既存の LM Studio 基盤を流用) で「日本語クエリ → VLM キャプション文体の英語記述 + キーワード列」に書き換えるステップを追加。

- LLM クエリ書き換えが画像検索精度を一貫して改善するという報告が複数: GRAPE は R@1 +4.5% ([arXiv:2509.23370](https://arxiv.org/pdf/2509.23370))、対話的画像検索 ([arXiv:2404.18746](https://arxiv.org/abs/2404.18746))、クロスリンガル検索のクエリ拡張 ([arXiv:2511.19325](https://arxiv.org/pdf/2511.19325))。
- 書き換え結果は埋め込み照合と BM25 の両方に効く。インデックス側のキャプション語彙にクエリを寄せる HyDE 的発想が鍵。

### ④ 「該当なし」判定の導入

CLIP 系スコアは modality gap のため絶対閾値が当てにならない。相対的な判定が堅実:

1. top-1 と top-k のスコア差・比、またはコレクション内スコア分布の分位点による相対閾値
2. ネガティブプロンプト(「無関係な画像」等)とのスコア比較 (CLIPN [ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_CLIPN_for_Zero-Shot_OOD_Detection_Teaching_CLIP_to_Say_No_ICCV_2023_paper.pdf) の発想)
3. 低確信時は UI 上で「見つかりませんでした + 参考として雰囲気が近いもの」と区別して表示

Qdrant の `score_threshold` を使う場合は fusion 後ではなく各 prefetch 段に掛ける(RRF 後のスコアは順位ベースで意味が変わるため)。

### ⑤ (任意) VLM リランカー

上位 20〜50 件を Qwen2.5-VL に「クエリと画像が合致するか」スコアリングさせる。④の該当なし判定も兼ねられる。レイテンシ増とのトレードオフ。専用マルチモーダルリランカー [jina-reranker-m0](https://huggingface.co/jinaai/jina-reranker-m0) もあるが非商用ライセンスに注意。

### ⑥ 着手前に評価セットを作る

「クエリ → 正解画像」のペアを 30〜50 件作り、recall@k / nDCG を測れるようにしておく。①〜⑤のどれが効いたかを定量判断するための前提。

## 参考: 類似事例

メトロポリタン美術館オープンアクセス絵画 5,280 点での実装例 [museum-semantic-search](https://github.com/derekphilipau/museum-semantic-search) は本システムと構成がほぼ同じ(画像埋め込み + AI 生成記述のテキスト埋め込み + キーワードを RRF 融合)。知見:

- AI 生成記述へのテキスト埋め込み検索はキーワード検索より関連性が大幅に高い(20 クエリ中 13 勝 vs 3 勝)
- VLM 記述には視覚的誤認が混入するが、それでも検索関連性は改善する
- 作家名・流派などの固有名詞は埋め込みより BM25/タグ側で受けるべき(CLIP 系は固有名詞に弱い)

## 採用判断と実行計画(精度優先)

精度向上をゴールとした場合の採否と、評価ゲート付きの 4 フェーズ計画。

### 採否

| 提案 | 採否 | 判断理由 |
|---|---|---|
| ⑥ 評価セット | **採用(最初)** | 計測なしでは効果判断不能。全フェーズのゲートになる |
| ③ LLM クエリ書き換え | **採用** | 日本語→英語書き換えは `text_semantic` だけでなく、英語 90% で学習された SigLIP2 の `image_semantic` 検索にも効く。再インデックス不要で先行投入できる |
| ② ハイブリッド + RRF | **採用** | `image_semantic` の活用は再インデックス不要の即効薬。BM25 sparse は再インデックス時に追加 |
| ①(B) 日本語キャプション + Ruri(英語キャプションも残す) | **採用** | 精度ポテンシャル最大 (JMTEB Retrieval で e5 比 +11pt)。ただし (A) との優劣は評価セットでオフライン比較してから確定 |
| ④ 該当なし判定 | **採用(最後)** | 返すものの質が上がった後に「返さない判断」を載せる方が閾値設計が安定する |
| ⑤ VLM リランカー | **保留** | レイテンシコスト大。Phase 3 終了時点で recall は高いが precision@上位 が不足する場合のみ投入 |

### Phase 0: 評価基盤(必須・スキップ不可)

- 「日本語クエリ → 正解画像」30〜50 件の評価セットを作成。タグがヒットするクエリと**しないクエリ(今回の問題ケース)を半々程度**含める
- recall@10 / nDCG@10 を測る計測スクリプトを用意し、現行システムでベースラインを計測

### Phase 1: 再インデックス不要の改善(クイックウィン)

1. ③: LM Studio の LLM で日本語クエリ → 英語キャプション風記述に書き換え
2. ②の一部: 書き換え後クエリで `image_semantic`(保存済み・未使用)と `text_semantic` を両方検索し、RRF 融合
3. 計測 → ベースライン比で改善を確認

### Phase 2: 再インデックスを伴う本命の改善

1. 評価セットを使い、キャプション埋め込みを **(A) multilingual-e5/BGE-M3 × 英語キャプション** vs **(B) Ruri × 日本語キャプション** でオフライン比較し、勝った方を採用
2. VLM プロンプトを英日両キャプション生成に変更。`text_semantic`(新モデル)+ BM25 sparse(英語キャプション + タグ)を追加して再インデックス — 既存の Blue/Green リインデックス ([docs/runbooks/reindex.md](runbooks/reindex.md)) でゼロダウンタイム切り替え
3. 3 系統 RRF 融合に切り替えて計測。既存ルールベースリランカーの重みもここで再調整

### Phase 3: 該当なし判定

- Phase 2 までのスコア分布を評価セットで観察し、相対閾値(top-1 と top-k の差・分位点)を設計
- 低確信時は「参考結果」として UI 上で区別表示

### 運用ルール

- 各フェーズの終わりに評価セットで計測し、**改善しなければ次に進まず原因分析**するゲート運用
- 実装は Phase 1 を `/kiro:spec-init` で 1 スペックとして起こす粒度から始める

## Phase 0 実施結果 (2026-06-10)

### 成果物

| 成果物 | パス |
|---|---|
| 評価セット生成スクリプト | `scripts/build_eval_set.py` |
| 評価セット (34 クエリ) | `config/eval_queries.json` |
| 計測スクリプト | `scripts/eval_search.py` |
| ベースライン計測結果 | `docs/eval-results/baseline.json` |

- 対象: `artworks_current` → `artworks_aic_v1` (380 件)
- 正解集合はインデックス済みの motif/mood/style タグまたはキャプション正規表現から決定論的に生成
- クエリ分類 (tag_hit / tag_miss) は本番と同じ `QueryParser` で機械判定

### ベースライン計測値 (k=10)

| group | n | precision@10 | recall@10 | nDCG@10 |
|---|---|---|---|---|
| overall | 34 | 0.497 | 0.497 | 0.500 |
| tag_hit | 27 | 0.604 | 0.604 | 0.606 |
| **tag_miss (純粋ベクトル検索)** | 7 | **0.086** | **0.086** | **0.093** |

- **tag_miss (フィルタなし・コサイン類似度のみ) の nDCG@10 は 0.093**。「キーワードがヒットしないと結果が微妙」という体感が定量的に裏付けられた。雰囲気系クエリ (「もの悲しい」「厳かな」等) はほぼ全滅 (P@10=0.0)。
- tag_hit のスコアが高いのは「正解集合 = フィルタと同じタグ」という循環があるため (フィルタ経路の回帰ガードとして有効だが、改善幅の評価は tag_miss 側を主に見ること)。

### 計測過程で発見したバグ (Phase 1 前に修正推奨)

**バグ A: モチーフ抽出の部分文字列誤爆** (`services/search/query_parser.py`)

motif_jp_map の日本語表現を正規化後の部分文字列マッチで当てているため、短い表現が複合語に誤爆する:

| クエリ | 誤抽出されたフィルタ | 原因 |
|---|---|---|
| 印**象**派の作品 | `elephant` | 象 |
| ラフ**なス**ケッチ | `eggplant` | なす (正規化でひらがな化) |
| ノス**タル**ジック | `barrel` | タル |
| 劇的で迫力のある場**面** | `mask` | 面 |
| **風**景 | `wind` | 風 |
| **天**気 | `heaven` | 天 |

**バグ B: フィルタが 0 件のときベクトル検索へのフォールバックがない** (`services/search/app.py`)

抽出されたモチーフタグがインデックス内に 1 件も存在しない場合 (例: 「夜の情景」→ `night` タグ付き作品なし)、MatchAny フィルタが全件除外して**結果 0 件**を返す。キャプションには "night" を含む作品が 4 件あるのに到達できない。バグ A と複合すると「印象派の作品」→ `elephant` フィルタ → 0 件、のような壊滅的挙動になる (ベースラインで該当 9 クエリが P@10=0.0)。

### 次のアクション

1. **Phase 0.5 (推奨)**: バグ A (単語境界または最小文字数の導入、形態素ベースの抽出) とバグ B (フィルタ結果 0 件時のベクトル検索フォールバック) を修正し、再計測。Phase 1 以前に tag_hit 側の壊滅ケースが解消されるはず
2. Phase 1 (クエリ書き換え + image_semantic RRF 融合) に着手し、`scripts/eval_search.py --label phase1` で tag_miss の改善幅を計測

## Phase 0.5 実施結果 (2026-06-10): バグ A / B の修正

### 修正内容

**バグ A — SudachiPy による形態素境界チェック** (`services/search/query_parser.py`)

- `sudachipy` + `sudachidict-core` を依存に追加 (pyproject.toml)
- モチーフ/色の辞書表現マッチを「形態素境界に開始・終了が揃った場合のみ採用」に変更。「印象派」→elephant、「ラフなスケッチ」→eggplant 等の複合語内部への誤爆を排除
- トークナイザ利用不可時は従来の substring マッチに自動フォールバック (挙動劣化のみで停止しない)
- 付随変更: 「青い」が 1 形態素になるため _COLOR_MAP に い形容詞形 (赤い/青い/白い/黒い/黄色い/茶色い) を追加。複合語内部マッチ廃止で到達不能になった同義語 (スカイライン→sky, ムーンライト→moon) は motif_jp_map.json に明示エントリを追加
- 回帰テスト: `tests/test_query_parser.py::TestMorphemeBoundary` (9 件)

**バグ B — フィルタ 0 件時のベクトル検索フォールバック** (`services/search/app.py`)

- フィルタ適用検索が 0 件の場合、フィルタなしの純粋ベクトル検索で再検索
- テスト: `tests/test_search_service.py` に 2 件追加
- テストスイート全体: 626 passed / 6 skipped

### 計測結果 (k=10, 型分類は修正後パーサで再生成: tag_hit 21 / tag_miss 13)

| group | baseline nDCG@10 | Phase 0.5 nDCG@10 | 変化 |
|---|---|---|---|
| overall | 0.500 | **0.523** | +0.023 |
| tag_hit | 0.779 | 0.779 | ±0 (回帰なし) |
| tag_miss | 0.050 | **0.109** | +0.059 (約2倍) |

クエリ単位では、誤フィルタで 0 件/汚染されていた 5 クエリが回復 (例: 「印象派の作品」 nDCG 0.00→0.28、「ノスタルジックな雰囲気」 0.00→0.14)。**悪化したクエリはゼロ**。

### 解釈

- バグ修正により「誤フィルタで壊滅」は解消したが、回復後のスコアが低水準なのは**純粋ベクトル検索 (SigLIP2 text-text) の品質そのものが低いため**。根本原因分析の通り
- tag_miss nDCG 0.109 が Phase 1 (LLM クエリ書き換え + image_semantic RRF 融合) のベースラインとなる

## Phase 1 実施結果 (2026-06-11): LLM クエリ書き換え + RRF 融合 — ゲート通過

詳細は [eval-results/phase1-summary.md](eval-results/phase1-summary.md) を参照。スペック: `.kiro/specs/query-rewrite-rrf-fusion/`(全タスク完了)。

### 実装内容

- ③ LLM クエリ書き換え: 日本語クエリ → 英語キャプション風記述への書き換えステップを追加 (`services/search/query_rewriter.py`)。採用モデルは qwen/qwen3.5-9b(チャットテンプレートで thinking 無効化、timeout 5s、失敗時は元クエリで劣化継続)
- ②の一部: 書き換え後クエリで `text_semantic` + `image_semantic`(保存済み・未使用だった資産)を一括検索し RRF 融合 (k=60, 系統別取得 2×limit) (`services/search/fusion.py`, `shared/qdrant/repository.py`)

### 計測結果 (k=10, tag_hit 21 / tag_miss 13)

| group | Phase 0.5 nDCG@10 | Phase 1 nDCG@10 | ゲート | 判定 |
|---|---|---|---|---|
| tag_miss | 0.109 | **0.284** | > 0.109 | ✅ (約 2.6 倍) |
| tag_hit | 0.779 | **0.827** | ≥ 0.759 | ✅ (悪化なし) |
| overall | 0.523 | **0.620** | — | 参考 |

### 要因分解と解釈

- **改善の土台は RRF 融合(image_semantic クロスモーダル)の寄与** (tag_miss 0.109 → 0.224)。書き換えがそれをさらに 0.284 へ押し上げる。根本原因分析「SigLIP2 の本来の得意領域はテキスト→画像」の見立て通り
- 書き換えモデル比較 (qwen3-32b / qwen3.5-35b / qwen3.5-9b) では qwen3.5-9b が tag_miss / overall とも最良。レイテンシも p95 1.4s で目標 (< 2s) 内
- LM Studio 停止時の劣化パス(融合のみ)でも baseline を上回るため、書き換えは「外れても損しない」追加レイヤーとして機能

### Phase 2 への持ち越し事項

- thinking 有効モデル + `response_format: json_schema`(VLM 抽出)は思考が caption に混入するリスクあり。Phase 2 で VLM プロンプトを英日両キャプション生成に変更する際、json_schema を外して自由生成 + `</think>` 後の JSON 抽出方式への変更を検討
- 次の作業: ①の **(A) multilingual-e5/BGE-M3 × 英語キャプション** vs **(B) Ruri × 日本語キャプション** のオフライン比較

## Phase 2 オフライン比較 実施結果 (2026-06-11): 採用モデル確定 — ゲート通過

Phase 2 の入口である「①(A) e5/BGE-M3 vs ①(B) Ruri のオフライン比較」を実施。詳細は [eval-results/caption-embedding-summary.md](eval-results/caption-embedding-summary.md) を参照。スペック: `.kiro/specs/caption-embedding-offline-eval/`(全タスク完了)。

### 実施内容

- 単系統ブルートフォース評価ハーネスを新設 (`scripts/eval_caption_embedding.py`)。キャプション埋め込みのみ (RRF 融合・フィルタ・リランカーなし) で候補モデル間の品質差を分離計測。Qdrant は読み取り専用 scroll のみで本番無影響
- (B) 案の前提データとして、日本語キャプション 380/380 件を VLM 画像再抽出 (qwen3.5-35b-a3b、json_schema 不使用の素テキスト生成) で生成 (`config/eval_captions_ja.json`)。Phase 1 持ち越し事項の「json_schema を外す方式」が日本語キャプションで有効と確認 (思考混入ゼロ)
- 書き換えクエリは事前固定ファイル (`config/eval_rewritten_queries.json`、fallback 0 件) を全構成で共有し公平比較。rewritten セットは英語キャプション構成のみに適用 (非対称マトリクス)
- 指標関数は `scripts/eval_metrics.py` に共有モジュール化 (`eval_search.py` と数値同一性を回帰テストで担保)

### 計測結果 (tag_miss nDCG@10、単系統・k=10。構成ごとのベスト)

| 構成 | tag_miss nDCG@10 | tag_hit | overall | ゲート (> 現行 0.109) |
|---|---|---|---|---|
| **(A) e5-large-en (raw)** | **0.497** | 0.697 | 0.620 | ✅ |
| (A') bge-m3-en (raw) | 0.475 | 0.593 | 0.548 | ✅ |
| (B) ruri-v3-ja (raw) | 0.335 | 0.653 | 0.531 | ✅ |
| 現行 siglip2 単系統 (raw / rewritten) | 0.109 / 0.143 | 0.113 / 0.210 | 0.112 / 0.184 | (基準) |

※ 本表は単系統ブルートフォース値であり、Phase 1 E2E 値 (tag_miss 0.284、書き換え + RRF 融合込み) とはプロトコルが異なる。e5-large-en は融合なしの単系統だけで Phase 1 E2E 値を大きく超えており、再インデックスに見合う改善幅と判断。

### 採用判定

- **採用: (A) multilingual-e5-large × 既存英語キャプション** (`query: ` / `passage: ` プレフィックス、1024 次元)
- (B) Ruri v3 は不採用: tag_miss で候補中最下位 (0.335)。日本語キャプションの新規生成・保守コストを正当化する優位性がない。これにより Phase 2 本実装で VLM プロンプトの英日両キャプション生成への変更は**不要**になった (①(B)・②の競合考慮も解消)
- e5 は raw 0.497 vs rewritten 0.480 とほぼ同等で、書き換え失敗時のフォールバック耐性が高い。書き換えの位置づけ (継続/簡略化) は Phase 2 本実装の E2E 計測で再評価

### 次のアクション

1. Phase 2 本実装: `text_semantic` を multilingual-e5-large に置き換え + BM25 sparse 追加で再インデックス (Blue/Green、[runbooks/reindex.md](runbooks/reindex.md))
2. 3 系統 RRF 融合に切り替えて E2E 計測 (`scripts/eval_search.py`)、リランカー重みの再調整

## Phase 2 本実装 実施結果 (2026-06-11): e5 + BM25 ハイブリッド切替 — ゲート通過

スペック: `.kiro/specs/e5-bm25-hybrid-reindex/`。`text_semantic` を multilingual-e5-large (1024 次元、`query: `/`passage: ` プレフィックス) に置き換え、BM25 sparse (`bm25` named sparse vector、IDF はサーバ側 modifier) を追加し、検索 API を 3 系統 RRF 融合 (`search_mode=hybrid`) に切り替えた。

### 実施内容

- migrate モード (`reindex migrate --target-version aic_v2 --source artworks_aic_v1`) で旧コレクションを scroll 変換。payload・image_semantic はコピー、text_semantic (e5 passage) と bm25 のみ新規計算 (VLM 非依存・決定論的)。380 件を約 17 秒で構築
- ValidationGate 通過後にエイリアス切替 (`artworks_current` → `artworks_aic_v2`)、`SEARCH_MODE=hybrid` (compose env) と対で切替。ロールバック = `rollback --to aic_v1` + `SEARCH_MODE=legacy` (コード再デプロイ不要、統合スモークで往復確認済み)
- ValidationGate サンプルは `scripts/build_reindex_samples.py` で schema v2 (e5 1024 次元の事前計算ベクトル + bm25 sparse) に再生成
- リランカー重みは設定化 (`RERANK_W_*`) のみで既定値 (現行定数と同値) のまま。ゲート通過のため再調整は実施せず (Req 5.5 該当なし)

### 計測結果 (E2E、k=10、tag_hit 21 / tag_miss 13)

| 構成 | tag_miss nDCG@10 | tag_hit nDCG@10 | overall nDCG@10 | ゲート |
|---|---|---|---|---|
| **Phase 2 hybrid (text=raw)** ★採用 | **0.647** | **0.978** | **0.851** | ✅ (> 0.284 かつ tag_hit 悪化なし) |
| Phase 2 hybrid (text=rewritten) | 0.598 | 0.963 | 0.824 | ✅ |
| Phase 1 (qwen3.5-9b、基準) | 0.284 | 0.827 | — | (基準) |

- **`text_branch_query_source` は raw を採用** (オフライン比較の傾向 raw 0.497 > rewritten 0.480 と整合)。e5 系統は元の日本語クエリ直接埋め込みが最良で、書き換えは image_semantic (SigLIP2) と bm25 の英語系統でのみ使用
- tag_miss nDCG@10 は 0.284 → **0.647 (+0.363、2.3 倍)**。tag_hit も 0.827 → 0.978 と改善
- レイテンシ (書き換え込み E2E、ウォーム状態): p50 1.578s / **p95 1.803s** (< 2s 目標内)。コールド込み初回は p95 5.1s (モデルロード・キャッシュ起因) のため、サービス再起動直後はウォームアップ推奨
- 結果 JSON: [eval-results/phase2-hybrid-raw.json](eval-results/phase2-hybrid-raw.json) / [phase2-hybrid-rewritten.json](eval-results/phase2-hybrid-rewritten.json) / [phase2-latency.json](eval-results/phase2-latency.json)

### 解釈と次のアクション

- 書き換えの位置づけ: text 系統 (e5) は raw 直接でよく、書き換えの寄与は bm25 系統の前提条件 (英語トークナイズ) と image_semantic 用に限定された。書き換え失敗時は bm25 除外 + raw e5 で劣化継続するため、可用性面の依存も低下
- 旧コレクション `artworks_aic_v1` は安定確認後に `reindex drop-collection artworks_aic_v1` で削除可 (ロールバック猶予として当面保持)
- Phase 3 (該当なし判定) に進む根拠が整った: recall 0.821 / tag_miss 0.577 の水準でスコア閾値設計が可能

## 主要出典

- [SigLIP2 論文 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786)
- [Jina CLIP: Your CLIP Model Is Also Your Text Retriever (arXiv:2405.20204)](https://arxiv.org/abs/2405.20204)
- [CLIP Behaves like a Bag-of-Words Model Cross-modally (arXiv:2502.03566)](https://arxiv.org/abs/2502.03566)
- [Mind the Gap: modality gap 分析 (arXiv:2203.02053)](https://arxiv.org/abs/2203.02053)
- [Qdrant: Hybrid Search Revamped](https://qdrant.tech/articles/hybrid-search/)
- [Qdrant: Hybrid Queries ドキュメント](https://qdrant.tech/documentation/search/hybrid-queries/)
- [Ruri: Japanese General Text Embeddings (arXiv:2409.07737)](https://arxiv.org/abs/2409.07737)
- [オージス総研: マルチモーダル AI を使った画像検索](https://www.ogis-ri.co.jp/otc/hiroba/technical/multimodal-image-search/part1.html)
- [museum-semantic-search (Met コレクション実装例)](https://github.com/derekphilipau/museum-semantic-search)
