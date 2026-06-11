"""QueryParser: 自然言語クエリをsemantic_query + filters + boostsに分解する。"""

import json
import logging
import unicodedata
from functools import lru_cache
from pathlib import Path

from shared.models.search import ParsedQuery, QueryBoosts, QueryFilters

logger = logging.getLogger(__name__)

_KATAKANA_START = ord("ァ")
_KATAKANA_END = ord("ヶ")
_KATA_HIRA_OFFSET = 0x60


def _nfkc_lower(s: str) -> str:
    """NFKC 正規化 + ASCII小文字化 (カナはそのまま)。"""
    return unicodedata.normalize("NFKC", s).lower()


def _kata_to_hira(s: str) -> str:
    """全角カタカナ→ひらがな変換 (1文字対1文字なので文字位置は保存される)。"""
    return "".join(
        chr(ord(c) - _KATA_HIRA_OFFSET)
        if _KATAKANA_START <= ord(c) <= _KATAKANA_END
        else c
        for c in s
    )


def _normalize(s: str) -> str:
    """表記揺れ正規化: NFKC + 全角カタカナ→ひらがな + ASCII小文字化。

    「ネコ」「ねこ」を同一視するため、カタカナをひらがなに変換する。
    NFKC で半角カナ・全角英数も canonical 形に揃える。
    漢字 (例: 猫) は別表記のため、ひらがな別名を辞書側に持たせて吸収する。
    """
    return _kata_to_hira(_nfkc_lower(s))


@lru_cache(maxsize=1)
def _sudachi_tokenizer():
    """SudachiPy トークナイザを遅延生成する。利用不可なら None。

    辞書ロードに失敗してもパーサ全体は substring マッチで動作継続する
    (境界チェックなし = 従来挙動へのフォールバック)。
    """
    try:
        from sudachipy import dictionary, tokenizer

        return dictionary.Dictionary().create(), tokenizer.Tokenizer.SplitMode.A
    except Exception as e:  # pragma: no cover - 環境依存
        logger.warning("SudachiPy unavailable, falling back to substring match: %s", e)
        return None


def _word_boundaries(nfkc_query: str) -> set[int] | None:
    """形態素境界の文字インデックス集合を返す。トークナイザ不在時は None。

    「印象派」の中の「象」(elephant) のような複合語内部への部分文字列誤爆を
    防ぐため、辞書表現のマッチ開始/終了位置が形態素境界に一致するかの判定に使う。
    """
    tok = _sudachi_tokenizer()
    if tok is None:
        return None
    tokenizer_obj, mode = tok
    boundaries = {0}
    pos = 0
    for m in tokenizer_obj.tokenize(nfkc_query, mode):
        pos += len(m.surface())
        boundaries.add(pos)
    return boundaries


def _contains_aligned(expr: str, hira_query: str, boundaries: set[int] | None) -> bool:
    """正規化済み表現が、形態素境界に揃った位置で query に含まれるか判定する。

    boundaries が None (トークナイザ不在) の場合は従来の substring 判定。
    カタカナ→ひらがな変換は1文字対1文字なので、NFKC 文字列上で計算した
    境界インデックスを hira_query にそのまま適用できる。
    """
    if boundaries is None:
        return expr in hira_query
    start = hira_query.find(expr)
    while start != -1:
        if start in boundaries and (start + len(expr)) in boundaries:
            return True
        start = hira_query.find(expr, start + 1)
    return False

# 日本語色名 → 英語正規化形
# 漢字1文字キーは「金属」「黄金」「銀河」「茶碗」等の複合語誤爆を避けるため
# 「〜色」の明示形を使用する。
_COLOR_MAP: dict[str, str] = {
    "赤": "red",
    "青": "blue",
    "緑": "green",
    "黄色": "yellow",
    "金色": "gold",
    "銀色": "silver",
    "白": "white",
    "黒": "black",
    "紫": "purple",
    "ピンク": "pink",
    "オレンジ": "orange",
    "茶色": "brown",
    "灰色": "gray",
    "水色": "teal",
    # い形容詞形: 形態素境界チェック導入後は「青い」が1形態素になるため、
    # 名詞形「青」だけでは「青い空」にマッチしなくなる。明示形を持たせる。
    "赤い": "red",
    "青い": "blue",
    "白い": "white",
    "黒い": "black",
    "黄色い": "yellow",
    "茶色い": "brown",
}

# 質感・素材の日本語表現 → SigLIP2 への英語ヒント。
# semantic_query に英訳的に追記して意味埋め込みに質感情報を載せる。
_TEXTURE_EXPANSIONS: dict[str, str] = {
    "つや消し": "matte surface",
    "ツヤ消し": "matte surface",
    "つやけし": "matte surface",  # 全かな表記 (ツヤけし→つやけし も含む)
    "金属": "metallic surface",
    "光沢": "glossy shiny surface",
    "つや": "glossy",
    "ツヤ": "glossy",
    "マット": "matte surface",
    "つるつる": "smooth glossy",
    "ざらざら": "rough textured",
    "なめらか": "smooth",
    "粗い": "rough textured",
    # 「きらきら」系の擬態語・動詞は brightness ではなく
    # sparkle/glitter の質感として SigLIP2 にヒントを渡す。
    # 抽象語 (sparkling/glittering) だけだと光沢生地と混同されるため、
    # SigLIP2 が画像-キャプション学習で接していそうな具体名詞
    # (stars, jewels, gems, fireworks 等) を併記して照準を絞る。
    "光り輝く": "shining radiant glowing light",
    "きらきら": (
        "sparkling glittering stars jewels gems "
        "twinkling lights points of light on dark background"
    ),
    "キラキラ": (
        "sparkling glittering stars jewels gems "
        "twinkling lights points of light on dark background"
    ),
    "煌びやか": "sparkling shimmering ornate jewels gold ornament",
    "煌めき": "sparkling shimmering stars jewels twinkling",
    "煌めく": "sparkling shimmering stars jewels twinkling",
    "輝く": "shining radiant glowing star sun light",
    "眩しい": "bright dazzling sunlight glare",
    "まぶしい": "bright dazzling sunlight glare",
}


@lru_cache(maxsize=1)
def _load_motif_map() -> list[tuple[str, str]]:
    """config/motif_jp_map.json から (正規化JP, EN) ペアを構築する。

    JSONは EN→[JP list] 形式。1つの日本語表現が複数の英語タグに
    マッチし得る（例: "海"→sea, ocean）。
    長い日本語表現を先にマッチさせるため、文字数降順でソートして返す。
    JP は事前に _normalize() で正規化する (カタカナ→ひらがな等)。
    """
    config_path = Path(__file__).resolve().parents[2] / "config" / "motif_jp_map.json"
    with open(config_path, encoding="utf-8") as f:
        data: dict[str, list[str]] = json.load(f)

    pairs: list[tuple[str, str]] = []
    for en_tag, jp_list in data.items():
        if en_tag.startswith("_"):
            continue
        for jp_expr in jp_list:
            pairs.append((_normalize(jp_expr), en_tag))

    # 長い表現を先にマッチさせる（例: "火山" を "火" より先に）
    pairs.sort(key=lambda x: len(x[0]), reverse=True)
    return pairs


@lru_cache(maxsize=1)
def _normalized_color_map() -> list[tuple[str, str]]:
    """_COLOR_MAP のキーを正規化したリストを返す。"""
    return [(_normalize(jp), en) for jp, en in _COLOR_MAP.items()]


@lru_cache(maxsize=1)
def _normalized_texture_map() -> list[tuple[str, str]]:
    """_TEXTURE_EXPANSIONS のキーを正規化し、長いキー優先でソートして返す。"""
    items = [(_normalize(jp), en) for jp, en in _TEXTURE_EXPANSIONS.items()]
    items.sort(key=lambda x: -len(x[0]))
    return items


# 明るさ関連の日本語表現 → brightness_min値
# 「画像全体が明るい」を意味する語のみ。点状の光・煌めき表現
# (きらきら/輝く/煌めく/眩しい等) は質感寄りなので _TEXTURE_EXPANSIONS 側で扱う。
_BRIGHTNESS_BRIGHT: list[str] = ["明るい", "明るく", "鮮やか"]
_BRIGHTNESS_DARK: list[str] = ["暗い", "暗く", "暗め", "ダーク", "闇"]


@lru_cache(maxsize=1)
def _normalized_brightness_bright() -> list[str]:
    return [_normalize(s) for s in _BRIGHTNESS_BRIGHT]


@lru_cache(maxsize=1)
def _normalized_brightness_dark() -> list[str]:
    return [_normalize(s) for s in _BRIGHTNESS_DARK]


class QueryParser:
    """日本語自然言語クエリを構造化されたParsedQueryに分解する。"""

    def parse(self, query: str) -> ParsedQuery:
        """クエリを分解する。"""
        nfkc = _nfkc_lower(query)
        hira = _kata_to_hira(nfkc)
        boundaries = _word_boundaries(nfkc)

        color_tags = self._extract_colors(hira, boundaries)
        motif_tags = self._extract_motifs(hira, boundaries)
        brightness_min = self._extract_brightness(query)
        semantic_query = self._build_semantic_query(query)

        return ParsedQuery(
            semantic_query=semantic_query,
            filters=QueryFilters(
                color_tags=color_tags,
                motif_tags=motif_tags,
            ),
            boosts=QueryBoosts(
                brightness_min=brightness_min,
            ),
        )

    def _extract_colors(
        self, hira_query: str, boundaries: set[int] | None
    ) -> list[str]:
        """正規化済みクエリから色表現を抽出し、英語正規化形に変換する。"""
        found: list[str] = []
        seen: set[str] = set()
        for jp, en in _normalized_color_map():
            if en not in seen and _contains_aligned(jp, hira_query, boundaries):
                found.append(en)
                seen.add(en)
        return found

    def _extract_motifs(
        self, hira_query: str, boundaries: set[int] | None
    ) -> list[str]:
        """正規化済みクエリからモチーフ表現を抽出し、英語タグに変換する。

        形態素境界に揃ったマッチのみ採用する (「印象派」→象=elephant、
        「ラフなスケッチ」→なす=eggplant のような複合語内部への誤爆を防ぐ)。
        """
        found: list[str] = []
        seen: set[str] = set()
        for jp, en in _load_motif_map():
            if en not in seen and _contains_aligned(jp, hira_query, boundaries):
                found.append(en)
                seen.add(en)
        return found

    def _extract_brightness(self, query: str) -> float | None:
        """クエリから明るさ表現を検出し、brightness_min値を返す。"""
        nq = _normalize(query)
        for expr in _normalized_brightness_bright():
            if expr in nq:
                return 0.6
        for expr in _normalized_brightness_dark():
            if expr in nq:
                return 0.0  # 暗い = brightness_min低い値でフィルタ（上限として使うか要検討）
        return None

    def _build_semantic_query(self, query: str) -> str:
        """クエリ全体をsemantic_queryとして返す。

        SigLIP2が多言語対応のため日本語クエリをそのまま埋め込みに渡すが、
        質感・素材語が含まれていれば英語ヒントを末尾に追加して意味的な
        手がかりを補強する。マッチ判定はカナ正規化後に行うため
        「ツヤ消し」「つやけし」「つや消し」を同一視できる。
        """
        seen: set[str] = set()
        expansions: list[str] = []
        # 長いキーから順にマッチさせ、ヒット部分を作業文字列から除去する。
        # これにより「つや消し」が「つや」に再マッチして glossy も付くのを防ぐ。
        remaining = _normalize(query)
        for jp, en in _normalized_texture_map():
            if jp in remaining and en not in seen:
                expansions.append(en)
                seen.add(en)
                remaining = remaining.replace(jp, "")
        if not expansions:
            return query
        # 出力は元クエリ + 英訳ヒント。ユーザー入力の表記は保持する。
        return f"{query} ({', '.join(expansions)})"
