"""英単語の読みを CMUdict の発音からひらがなで付ける。

データセットの読みには英単語がそのまま残っている例がある (例: "We るっく ふぉわーど とぅ having")。
残った英単語を次の順で読みにする。

1. 1文字の英字と、大文字だけの3文字以下の略語 (DMM, US): アルファベットを1文字ずつ読む
2. CMUdict にある単語: 発音記号 (ARPAbet) を e2k の P2K でカタカナにしてからひらがなにする
3. "OneDrive" のような語: 大文字の位置で区切り、すべての部分が読めればつなげる

次の語は読めないものとして英字のまま残す。残った例は学習から除外される。
- CMUdict に無い語 (4文字以上の大文字語はブランド名が多く、1文字ずつ読むと誤りになりやすい: PASSIONE, SOMPO)
- 笑いを表す "w" "ww" (だぶりゅー ではなく わら と読むべきもの)
"""

import re
from functools import cache

from warabe_yomi.text import kata2hira

LETTERS = {
    "a": "えー", "b": "びー", "c": "しー", "d": "でぃー", "e": "いー", "f": "えふ", "g": "じー",
    "h": "えいち", "i": "あい", "j": "じぇー", "k": "けー", "l": "える", "m": "えむ", "n": "えぬ",
    "o": "おー", "p": "ぴー", "q": "きゅー", "r": "あーる", "s": "えす", "t": "てぃー", "u": "ゆー",
    "v": "ぶい", "w": "だぶりゅー", "x": "えっくす", "y": "わい", "z": "ぜっと",
}  # fmt: skip
# 英単語 (don't / Today’s のようなアポストロフィ入りも1語とする)
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
LAUGH = re.compile(r"w+")
# "OneDrive" → "One", "Drive"、"iPhone" → "i", "Phone"、"USBMemory" → "USB", "Memory"
CAMEL_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
# 全角英字は半角にしてから読む
FULLWIDTH_ALPHA = str.maketrans(
    {chr(c): chr(c - 0xFEE0) for c in [*range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}
)


@cache
def _cmudict() -> dict[str, list[list[str]]]:
    import cmudict

    return cmudict.dict()


@cache
def _p2k():
    import e2k

    return e2k.P2K()


def spell(word: str) -> str:
    return "".join(LETTERS[c] for c in word.lower())


@cache
def cmu_reading(word: str) -> str | None:
    prons = _cmudict().get(word.lower().replace("’", "'"))
    if not prons:
        return None
    reading = kata2hira(_p2k()(prons[0]))
    # P2K の出力に仮名と長音以外 (記号など) が混ざったら使わない
    if not all("ぁ" <= c <= "ゟ" or c == "ー" for c in reading):
        return None
    return reading


@cache
def word_reading(word: str) -> str | None:
    """英単語1語の読み (ひらがな)。読めなければ None。"""
    if LAUGH.fullmatch(word):
        return None
    if word.isalpha() and (len(word) == 1 or (word.isupper() and len(word) <= 3)):
        return spell(word)
    reading = cmu_reading(word)
    if reading is not None:
        return reading
    parts = CAMEL_PART.findall(word)
    if word.isalpha() and len(parts) >= 2 and "".join(parts) == word:
        readings = [word_reading(p) for p in parts]
        if all(r is not None for r in readings):
            return "".join(readings)
    return None


def read_english(text: str) -> str:
    """文中の英単語を、読めるものだけひらがなに置き換える。"""
    text = text.translate(FULLWIDTH_ALPHA)
    return WORD.sub(lambda m: word_reading(m.group()) or m.group(), text)


assert spell("DMM") == "でぃーえむえむ"
assert len(LETTERS) == 26
assert CAMEL_PART.findall("OneDrive") == ["One", "Drive"]
assert CAMEL_PART.findall("USBMemory") == ["USB", "Memory"]
assert CAMEL_PART.findall("iPhone") == ["i", "Phone"]
assert WORD.findall("don't stop, T-fal Today’s") == [
    "don't",
    "stop",
    "T",
    "fal",
    "Today’s",
]
assert word_reading("w") is None and word_reading("www") is None
assert word_reading("W") == "だぶりゅー" and word_reading("DMM") == "でぃーえむえむ"
assert "ＡＢｃ".translate(FULLWIDTH_ALPHA) == "ABc"
# アポストロフィ入りの大文字語は1文字ずつ読まず、CMUdict で読む (読めなければ None)
assert word_reading("I'M") == word_reading("i'm") is not None
assert word_reading("O'K") is None
