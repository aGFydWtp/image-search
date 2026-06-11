# スコア飽和バグ: hybrid モードで一致度が全件 100% になる

**発見日**: 2026-06-12
**状態**: 修正済み (A案を実装、コミット前)
**影響範囲**: `SEARCH_MODE=hybrid` のみ。legacy モードと検索結果の並び順には影響なし。

## 現象

hybrid モードで検索すると、API (`POST /api/artworks/search`) が返す `score` が
ほぼ全件 `1.0` に張り付く。実測ではデモクエリ「緑と金が入っていて、やさしい感じの
木のある風景」で 23/23 件が `score: 1.0` だった。UI 上は「一致度 100%」が並び、
スコアが情報として機能しない。

副作用として、マッチ理由「雰囲気が近い」も BM25 ヒット候補に無条件で付与されていた。

## 原因

3 つの前提のずれが連鎖して飽和が起きていた。

1. hybrid モードは e5 (`text_semantic`) / SigLIP2 (`image_semantic`) / **BM25 (`bm25`)**
   の 3 系統で検索する
2. `fuse_rrf` ([services/search/fusion.py](../services/search/fusion.py)) は融合時に
   `SearchResult.score` へ「各系統のスコアの最大値」を保持していた。これは全系統が
   コサイン類似度 [0, 1] だった legacy 時代の前提で、**BM25 の生スコアは有界でない**
   (実測で 5〜20 程度)
3. Reranker ([services/search/reranker.py](../services/search/reranker.py)) は
   `final = 0.65 × score + ボーナス` を計算して [0, 1] にクランプする。BM25 生スコアが
   約 1.54 を超えると `0.65 × score` だけで 1.0 を突き抜けるため、BM25 にヒットした
   候補はすべて `1.0` に飽和する

「雰囲気が近い」理由は `score >= 0.5` で付与されるため、BM25 生スコア (常に 0.5 超)
が紛れ込むと無条件に付いてしまう。

なお、検索結果の**並び順は RRF (順位ベース) で決まる**ため壊れていない。壊れていた
のは表示スコアとマッチ理由のみ。

## 検討した修正の選択肢

| 案 | 内容 | 評価 |
|---|---|---|
| **A (採用)** | `fuse_rrf` で score の最大値対象を dense 系統のみに限定し、sparse-only 候補は `score/(score+k)` で [0, 1] に正規化 | 最小変更。dense 候補のスコアはコサインのまま意味が保たれる |
| B | Reranker に渡す前に系統ごとに min-max 正規化 | バッチ内相対値になり、同じ作品でもクエリ毎にスコアが揺れる |
| C | 表示用スコアを RRF 融合スコアの正規化値に切り替え | スコアの意味が「順位の強さ」に変わり、コサイン前提の Reranker 再設計が必要 |

## 実施した対応 (A案)

- `fuse_rrf` に `branch_names` 引数を追加し、dense / sparse 系統を分離して管理
  - dense 系統にヒットした候補: コサインの最大値を保持 (BM25 生スコアは上書きしない)
  - sparse-only 候補: `score / (score + BM25_NORMALIZATION_K)` で [0, 1] に正規化
    (`BM25_NORMALIZATION_K = 10.0`、生スコア 10 → 0.5 になる想定レンジ)
  - `branch_names` 省略時は全系統 dense 扱いの後方互換
- 系統名 `"bm25"` は `fusion.BM25_BRANCH_NAME` を正本とし、app.py の branches 構築と
  fuse_rrf の sparse 判定の双方が参照する (名前ずれによるバグの静かな再発を防止)
- テスト: dense 優先 / sparse-only 正規化 / レガシー互換 / 入力非破壊を
  [tests/test_fusion.py](../tests/test_fusion.py)・
  [tests/test_search_hybrid.py](../tests/test_search_hybrid.py) でカバー

## 残課題

- **「雰囲気が近い」ラベルの精度**: bm25-only 候補でも正規化スコアが 0.5 以上
  (生スコア ≥ 10) なら「雰囲気が近い」が付く (reranker.py の `score >= 0.5` 判定)。
  以前の「無条件に付く」状態からは大幅に改善したが、キーワードヒットに意味的近さの
  ラベルが付く可能性は残る。理由生成を系統情報ベースに改める案を検討
- **`BM25_NORMALIZATION_K` の校正**: 10.0 は実測レンジ (5〜20) からの暫定値。
  評価データでの再校正余地あり
