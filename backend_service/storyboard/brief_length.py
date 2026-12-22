"""The film length a brief states ("a 30 s ad", "90 Sekunden", "30秒の広告"), in the app's languages (FE-3).

``briefSeconds`` in ``src/features/storyboard/briefLength.ts`` has the same rules; both are held to
``tests/fixtures/brief_length_cases.json``.
"""

from __future__ import annotations

import re
import unicodedata

# A shorter figure is a shot's length, unless it stands at the film's own word ("a 10 second teaser").
_MIN_FILM_SECONDS = 15
_L = r"[^\W\d_]"  # a letter of any script

# Digits work in any language; number words are English plus "one" (and a few tens) in the others, Han numerals in
# Chinese and Japanese, German number words up to 99 and Korean Sino numerals before a unit.
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
    "eine": 1, "einer": 1, "une": 1, "un": 1, "una": 1, "um": 1, "uma": 1, "одна": 1, "одну": 1, "один": 1,
    "zwei": 2, "deux": 2, "dos": 2, "dois": 2, "duas": 2, "две": 2, "два": 2,
    "dreißig": 30, "trente": 30, "treinta": 30, "trinta": 30, "тридцать": 30,
}
_SECONDS = rf"seconds?|secs?|s|sekunden?|sek|secondes?|segundos?|seg|секунд{_L}*|сек"
_MINUTES = rf"minutes?|mins?|minuten?|minutos?|минут{_L}*|мин"
# "三分之一" and "3분의 1" are a third, "一分一秒" is every moment.
_CJK_UNITS = r"秒|分钟|分鐘|分間|分(?!之|一秒)|초|분(?!의\s*\d)"
# Digits may follow a CJK letter ("一个1分钟"), not a Latin or Cyrillic one ("mp4s"); number words stand alone.
_NUMBER = (r"(?<![A-Za-z\u00c0-\u024f\u0400-\u04ff\d.,])[0-9]+(?:[.,][0-9]+)?"
           rf"|(?<![^\W_])(?:{'|'.join(_NUMBER_WORDS)})")
# Han numerals before a CJK unit, up to 99; "十分" alone is "very".
_HAN = {"一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_HAN_NUMBER = "(?!十分(?![钟鐘間]))[一二两兩三四五六七八九十]{1,3}"
_LENGTH = re.compile(
    rf"({_NUMBER})(?:[\s-]*({_SECONDS}|{_MINUTES})(?!{_L})|\s*({_CJK_UNITS}))|({_HAN_NUMBER})\s*({_CJK_UNITS})", re.I)
_MINUTE = re.compile(rf"^(?:{_MINUTES}|分钟|分鐘|分間|分|분)$", re.I)
# Not lengths: a decade ("in the 1980s", "the '70s", "late 90s", "a 90s-style advert", "los 80s"; read as one, the lead
# was told the film was 1980 s long and asked for hundreds of shots) and a time of day ("8点30分", "7時10分", "8시 5분").
_NOT_LENGTH = re.compile(
    r"\b\d{4}s\b|(?:\b(?:the|early|mid|late|los|os|años|anos|estilo)[\s-]+|['’])\d0s\b"
    r"|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia|stil)\b"
    r"|\d{1,2}\s*[点點時时시]\s*\d{1,2}\s*[分분]", re.I)

# A film's own word next to a short figure: "a 10 second teaser", "un anuncio de 10 segundos", "10秒の広告".
_FILM_WORDS = (
    "ads?|adverts?|advertisement|commercial|promo|spot|teaser|trailer|film|movie|video|sting|bumper|intro|werbung"
    "|werbespot|publicité|publicite|bande-annonce|vidéo|anuncio|comercial|tráiler|película|vídeo|anúncio|propaganda"
    f"|filme|реклам{_L}*|трейлер{_L}*|тизер{_L}*|ролик{_L}*|фильм{_L}*|видео")
_FILM_AFTER = re.compile(
    rf"[\s-]*(?:(?!(?:shots?|clips?)(?!{_L})){_L}+\s+)?(?:{_FILM_WORDS})(?!{_L})"
    r"|[の的장짜리]*\s*(?:広告|コマーシャル|CM|廣告|广告|광고|予告|预告|預告|예고편|トレーラー|트레일러|ティザー|티저|動画|映像|影片|视频|短片|영상|영화)",
    re.I)
_FILM_BEFORE = re.compile(rf"(?<!{_L})(?:{_FILM_WORDS})\s+(?:(?:of|von|mit|de|на|в)\s+)?$", re.I)
_ENDS_THERE = re.compile(
    rf"\s*(?:$|[.,;:!?)]|(?:for|about|with|für|über|mit|pour|sur|avec|para|sobre|con|com|для|про|о)(?!{_L}))", re.I)

_DE_ONES = {"ein": 1, "eins": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9}
_DE_TEENS = {"zehn": 10, "elf": 11, "zwölf": 12, "dreizehn": 13, "vierzehn": 14, "fünfzehn": 15, "sechzehn": 16,
             "siebzehn": 17, "achtzehn": 18, "neunzehn": 19}
_DE_TENS = {"zwanzig": 20, "dreißig": 30, "vierzig": 40, "fünfzig": 50, "sechzig": 60, "siebzig": 70, "achtzig": 80,
            "neunzig": 90}
_DE_WORD = re.compile(
    rf"(?<!{_L})(?:(?:({'|'.join(_DE_ONES)})und)?({'|'.join(_DE_TENS)})|({'|'.join(_DE_TEENS)}))(?!{_L})", re.I)
_KO = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
_KO_WORD = re.compile(rf"(?<!{_L})([일이삼사오육칠팔구]?)(십?)([일이삼사오육칠팔구]?)(?=\s*(초|분))")


def _han_number(text: str) -> int | None:
    """"三十" 30, "十五" 15, "五" 5; None for anything else."""
    tens, ten, ones = text.partition("十")
    if not ten:
        return _HAN.get(text)
    t = 1 if tens == "" else _HAN.get(tens)
    o = 0 if ones == "" else _HAN.get(ones)
    return None if t is None or o is None else t * 10 + o


def _german(m: re.Match[str]) -> str:
    ones, tens, teens = m.groups()
    if teens:
        return str(_DE_TEENS[teens.lower()])
    return str(_DE_TENS[tens.lower()] + (_DE_ONES[ones.lower()] if ones else 0))


def _korean(m: re.Match[str]) -> str:
    tens, ten, ones, unit = m.groups()
    if not ten:  # a lone digit is read only as "일 분" (one minute): "이 분" is also "this person"
        return "1" if tens == "일" and not ones and unit == "분" else m.group(0)
    return str((_KO[tens] if tens else 1) * 10 + (_KO[ones] if ones else 0))


def film_seconds(brief: str) -> float | None:
    """The film length the brief asks for, in seconds, or None when it names none: the largest figure, so a shot's
    length never wins, and a figure under 15 s only where it is said of the film itself."""
    text = _NOT_LENGTH.sub(" ", unicodedata.normalize("NFKC", brief or ""))
    text = _KO_WORD.sub(_korean, _DE_WORD.sub(_german, text))
    best: float | None = None
    for m in _LENGTH.finditer(text):
        word, latin, cjk, han, han_unit = m.groups()
        if word is None:
            amount = _han_number(han)
        else:
            amount = _NUMBER_WORDS.get(word.lower()) or float(word.replace(",", "."))
        if amount is None:
            continue
        seconds = float(round(amount * 60 if _MINUTE.match(latin or cjk or han_unit) else amount))
        if seconds < 2 or (best is not None and seconds <= best):
            continue
        after = text[m.end():]
        of_film = _FILM_AFTER.match(after) or (_FILM_BEFORE.search(text[:m.start()]) and _ENDS_THERE.match(after))
        if seconds >= _MIN_FILM_SECONDS or of_film:
            best = seconds
    return best
