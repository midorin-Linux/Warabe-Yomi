"""yomi の学習と評価で共通に使う文字列処理。重い依存を import しないこと。"""

import re

PROMPT_HEAD = "漢字かな交じり文: "
# 末尾を空白にすると空白単独のトークンになり境界が不安定なので、改行で終える
PROMPT_TAIL = "\nひらがな:\n"


def prompt(text: str) -> str:
    return f"{PROMPT_HEAD}{text}{PROMPT_TAIL}"


def source_text(p: str) -> str:
    assert p.startswith(PROMPT_HEAD) and p.endswith(PROMPT_TAIL)
    return p[len(PROMPT_HEAD) : -len(PROMPT_TAIL)]


def kata2hira(s: str) -> str:
    # ァ(U+30A1)〜ヶ(U+30F6) をひらがなへ。長音「ー」などはそのまま
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


# 読みに残してよい句読点・括弧類と空白。これ以外の記号 (& % # / ~ : ★ ♪ など) は日本語で読む
PUNCTUATION = frozenset(
    "、。，．､｡,."  # 句読点
    "「」『』（）()［］[]【】〈〉《》｢｣〔〕｛｝{}〝〟“”‘’\"'"  # 括弧・引用符
    "！？!?・･…‥"  # 感嘆符・疑問符・中黒・三点リーダー
    " \u3000"  # 空白 (半角・全角)
)


# 読みに残った記号は、文脈によらずこの読みに置き換える。表に無い記号 (^ ― 絵文字など) が
# 残った例は学習から除外する
SYMBOL_READINGS = {
    "/": "すらっしゅ", "／": "すらっしゅ", "\\": "ばっくすらっしゅ", "＼": "ばっくすらっしゅ",
    ":": "ころん", "：": "ころん", ";": "せみころん", "；": "せみころん",
    "#": "しゃーぷ", "＃": "しゃーぷ", "♯": "しゃーぷ",
    "&": "あんど", "＆": "あんど", "@": "あっと", "＠": "あっと",
    "%": "ぱーせんと", "％": "ぱーせんと",
    "+": "ぷらす", "＋": "ぷらす", "-": "はいふん", "－": "はいふん", "‐": "はいふん",
    "−": "まいなす", "×": "かける", "÷": "わる", "±": "ぷらすまいなす",
    "=": "いこーる", "＝": "いこーる", "<": "しょうなり", "＜": "しょうなり",
    ">": "だいなり", "＞": "だいなり",
    "~": "から", "～": "から", "〜": "から",
    "*": "あすたりすく", "＊": "あすたりすく", "_": "あんだーばー", "＿": "あんだーばー",
    "|": "たてぼう", "｜": "たてぼう",
    "$": "どる", "＄": "どる", "¥": "えん", "￥": "えん", "€": "ゆーろ", "£": "ぽんど",
    "°": "ど", "℃": "ど",
    "★": "ほし", "☆": "ほし", "♪": "おんぷ", "♫": "おんぷ", "♬": "おんぷ",
    "■": "しかく", "□": "しかく", "●": "くろまる", "○": "まる", "◎": "にじゅうまる",
    "◆": "ひしがた", "◇": "ひしがた", "▲": "さんかく", "△": "さんかく",
    "▼": "ぎゃくさんかく", "▽": "ぎゃくさんかく",
    "♡": "はーと", "♥": "はーと", "❤": "はーと",
    "→": "やじるし", "←": "やじるし", "↑": "やじるし", "↓": "やじるし",
    "⇒": "やじるし", "⇔": "やじるし", "※": "こめじるし",
}  # fmt: skip
SYMBOLS = str.maketrans(SYMBOL_READINGS)
# 文末・句読点・空白の直前の波線は範囲 (から) ではなく伸ばす音 (きく〜 → きくー)
WAVE_AS_LONG = re.compile(r"[~～〜]+(?=$|[" + re.escape("".join(PUNCTUATION)) + r"])")


def read_symbols(s: str) -> str:
    """読みに残った記号を、表にあるものだけ読みに置き換える。"""
    return WAVE_AS_LONG.sub("ー", s).translate(SYMBOLS)


def is_hiragana_char(c: str) -> bool:
    # ひらがな・長音「ー」・句読点・括弧類・空白だけを許す
    return "\u3041" <= c <= "\u309f" or c == "ー" or c in PUNCTUATION


def is_hiragana_only(s: str) -> bool:
    """読みが英数字・記号も含めてすべてひらがなで書かれているか (句読点・括弧類は残してよい)。"""
    return all(is_hiragana_char(c) for c in s)


# 変換範囲の両端、長音と中黒は不変、範囲外 (U+30F7〜) は変換しない
assert kata2hira("コウコウマデバレエヲ、ヴ") == "こうこうまでばれえを、ゔ"
assert kata2hira("") == ""
assert kata2hira("ァ") == "ぁ" and kata2hira("ヶ") == "ゖ"
assert kata2hira("ー・") == "ー・"
assert kata2hira("ヷヺ") == "ヷヺ"
# 漢字・ひらがな・英数・記号は不変。混在してもよく、冪等
assert kata2hira("漢字かなABC123、。") == "漢字かなABC123、。"
assert kata2hira("カタカナとヒラガナ") == "かたかなとひらがな"
assert kata2hira(kata2hira("ガッコウ")) == kata2hira("ガッコウ")
# プロンプトの末尾は改行で、空白ではない
assert prompt("今日") == "漢字かな交じり文: 今日\nひらがな:\n"
assert prompt("").endswith("\n") and not prompt("x").endswith(" ")
assert source_text(prompt("今日")) == "今日"
# ひらがな・長音・句読点・括弧類・空白はよい
assert is_hiragana_only("うぃー るっく はびんぐ!(ゝゞ)【】・、。…「」『』？")
assert is_hiragana_only("ななじゅうぱーせんと、えむあんどえー")
assert is_hiragana_only("")
# 英字・数字・全角英数・漢字・踊り字・残ったカタカナ・半角カナ・丸数字は不可
for bad in ["We", "11", "ＡＢ１", "漢", "々", "ヷ", "ｱ", "①"]:
    assert not is_hiragana_only(f"あ{bad}い"), bad
# 句読点・括弧以外の記号、制御文字、異体字セレクタも不可 (読みにする)
for bad in "&＆%#/:~～〜-=+@★■♪→|―\t\n\ufe0f":
    assert not is_hiragana_only(f"あ{bad}い"), bad
# 記号の読みはすべてひらがなで、句読点・括弧類とは重ならない
assert all(is_hiragana_only(r) and r for r in SYMBOL_READINGS.values())
assert not set(SYMBOL_READINGS) & PUNCTUATION
assert read_symbols("がらす/たいねつ: え") == "がらすすらっしゅたいねつころん え"
assert read_symbols("「あ」、。") == "「あ」、。"
assert (
    read_symbols("きく〜") == "きくー"
    and read_symbols("かわいい～！") == "かわいいー！"
)
assert read_symbols("とうきょう〜おおさか") == "とうきょうからおおさか"

# 記号は読みに置き換わり、置換後はひらがなだけになる
assert read_symbols("あ/い:う") == "あすらっしゅいころんう"
assert is_hiragana_only(read_symbols("#~♪|-：～〜"))
assert read_symbols("We/") == "Weすらっしゅ" and not is_hiragana_only("Weすらっしゅ")
