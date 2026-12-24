"""The film length a brief states ("a 30 s ad", "anderthalb Minuten", "1分30秒の広告"), in the app's languages (FE-3).

``briefSeconds`` in ``src/features/storyboard/briefLength.ts`` has the same rules; both are held to
``tests/fixtures/brief_length_cases.json``.

The brief is first rewritten so that every length is a figure and a unit (words to digits, "half a minute" to 30 s,
"1:30" to 90 s), then the lengths are read, a minute's seconds or half with it. One that is there but not certain
("1.30 min", "1 hour 30 minutes") gives no length at all, never a wrong one.
"""

from __future__ import annotations

import math
import re
import unicodedata

# A shorter figure is a shot's length, unless it stands at the film's own word ("a 10 second teaser").
_MIN_FILM_SECONDS = 15
_L = r"[^\W\d_]"  # a letter of any script
_LATIN = r"A-Za-z\u00c0-\u024f\u0400-\u04ff"

# ---- number words ----
# One to nineteen and the tens, per language (Russian also as "двух минут", "двухминутный" need them).
_ONES = [
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen",
    "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept "
    "dix-huit dix-neuf",
    "un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis "
    "diecisiete dieciocho diecinueve",
    "um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis "
    "dezessete dezoito dezenove",
    "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать "
    "четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
    "одного двух трёх четырёх пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати "
    "четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати",
]
_TENS = [
    "ten twenty thirty forty fifty sixty seventy eighty ninety hundred",
    "dix vingt trente quarante cinquante soixante septante huitante nonante cent",
    "diez veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa cien",
    "dez vinte trinta quarenta cinquenta sessenta setenta oitenta noventa cem",
    "десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто",
    "десяти двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти девяноста ста",
]
_NUMBER_WORDS: dict[str, float] = {
    "une": 1, "una": 1, "uma": 1, "duas": 2, "одна": 1, "одну": 1, "одной": 1, "две": 2, "трех": 3, "четырех": 4,
    "veinticinco": 25, "catorze": 14, "quatre-vingt": 80, "quatre-vingts": 80, "one-hundred": 100, "ciento": 100,
    "cento": 100, "полтора": 1.5, "полторы": 1.5, "полутора": 1.5,
}
_NUMBER_WORDS.update({word: i + 1 for words in _ONES for i, word in enumerate(words.split())})
_NUMBER_WORDS.update({word: (i + 1) * 10 for words in _TENS for i, word in enumerate(words.split())})
_ATOM = "|".join(word.replace("-", r"[\s-]") for word in sorted(_NUMBER_WORDS, key=len, reverse=True))
_SPELLED = rf"(?:{_ATOM})(?:[\s-]+(?:(?:and|et|y|e|и)[\s-]+)?(?:{_ATOM}))*(?!{_L})"
_ATOMS = re.compile(rf"(?<!{_L})(?:{_ATOM})(?!{_L})", re.I)


def _spelled_number(text: str) -> float | None:
    """"forty-five" 45, "treinta y cinco" 35, "quatre-vingt-dix" 90; None for "two hundred"; of "one and two" the last."""
    parts = [_NUMBER_WORDS[re.sub(r"\s", "-", word)] for word in _ATOMS.findall(text.lower())]
    total, room = 0.0, math.inf
    for part in parts:
        if part >= room:
            return None if 100 in parts else parts[-1]
        total += part
        room = 100 if part == 100 else 20 if part in (60, 80) else 10 if part >= 20 and part % 10 == 0 else 0
    return total


# Han numerals before a CJK unit ("三十秒", "一分钟", "一百二十秒"); "十分" alone is "very".
_HAN = {"一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_HAN_DIGIT = "[一二两兩三四五六七八九]"
_HAN_NUMBER = "(?<![一二两兩三四五六七八九十百千零])(?!十分(?![钟鐘間]))[一二两兩三四五六七八九十百零]{1,6}"
_HAN_PARTS = re.compile(rf"(?:({_HAN_DIGIT}?)(百)零?)?(?:({_HAN_DIGIT}?)(十))?({_HAN_DIGIT}?)")


def _han_number(text: str) -> float | None:
    """"三十" 30, "十五" 15, "百二十" 120, "五" 5; None for anything else."""
    m = _HAN_PARTS.fullmatch(text)
    if not m:
        return None
    hundreds, hundred, tens, ten, ones = m.groups()
    return (_HAN.get(hundreds, 1) * 100 if hundred else 0) + (_HAN.get(tens, 1) * 10 if ten else 0) + _HAN.get(ones, 0)


_DE_ONES = {"ein": 1, "eins": 1, "eine": 1, "einer": 1, "einem": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5,
            "sechs": 6, "sieben": 7, "acht": 8, "neun": 9}
_DE_TEENS = {"zehn": 10, "elf": 11, "zwölf": 12, "dreizehn": 13, "vierzehn": 14, "fünfzehn": 15, "sechzehn": 16,
             "siebzehn": 17, "achtzehn": 18, "neunzehn": 19}
_DE_TENS = {"zwanzig": 20, "dreißig": 30, "vierzig": 40, "fünfzig": 50, "sechzig": 60, "siebzig": 70, "achtzig": 80,
            "neunzig": 90}
_DE_UNIT = rf"(?=[\s-]*(?:minuten?|min|minütig{_L}*|sekunden?|sek|sekündig{_L}*|stunden?)(?!{_L}))"
_DE_ONE = "|".join(sorted(_DE_ONES, key=len, reverse=True))
# "fünfundvierzig", "hundertzwanzig"; and only at a unit "drei", "zweieinhalb", "anderthalb" (also "zweiminütig").
_DE_WORD = re.compile(
    rf"(?<!{_L})(?:((?:ein)?hundert(?:und)?)?(?:(?:({_DE_ONE})und)?({'|'.join(_DE_TENS)})|({'|'.join(_DE_TEENS)}))"
    rf"(?:(?!{_L})|{_DE_UNIT})|(?:(anderthalb)|(?:ein)?(hundert)|({_DE_ONE})(einhalb)?){_DE_UNIT})", re.I)

_KO = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
_KO_DIGIT = "[일이삼사오육칠팔구]"
# A lone digit is a length only as "일 분" or where a length goes on ("이 분 삼십 초", "삼 분짜리"): "이 분" is also
# "this person".
_KO_WORD = re.compile(
    rf"(?<!{_L})(?:(백)?({_KO_DIGIT}?)(십)({_KO_DIGIT}?)(?=\s*[초분])|(백)({_KO_DIGIT}?)(?=\s*[초분])|(일)(?=\s*분)"
    rf"|({_KO_DIGIT})(?=\s*분\s*(?:짜리|반(?!{_L})|(?:[0-9]+|[일이삼사오육칠팔구십]+)\s*초)))")

# ---- rewriting ----
# Where a figure can start: not after a Latin or Cyrillic letter ("mp4s") or inside a number ("1,40", ".5"). A comma, a
# colon or a full stop that ends words is no part of one: "一只狐狸，40秒" and "广告：15秒" have "," and ":" after NFKC.
_START = rf"(?<![{_LATIN}\d])(?<!\d[.,:])(?<!(?!\.)[\W\d_]\.)(?<!^\.)"
# Not lengths: a decade ("in the 1980s", "the '70s", "the 80s and 90s", "a 90s-style advert", "los 80s"; read as one, the
# lead was told the film was 1980 s long and asked for hundreds of shots), an age ("in her 30s", "the over 60s",
# but not "our 30s ad") and a time of day ("8点30分", "7時10分", "8시 5분").
_NOT_LENGTH = re.compile(
    r"\b\d{4}s\b|(?:\bover-|\b(?:the[\s-]+over|the|early|mid|late|los|os|años|anos|estilo)[\s-]+|['’]"
    r"|\b(?:his|her|their|my|your|our|its|sus|seus)[\s-]+"
    r"(?!\d0s[\s-]+(?:ads?|adverts?|films?|movie|videos?|trailer|teaser|spots?|clips?|commercial|promo)\b))"
    r"\d0s(?:(?:\s*[,/–-]\s*|\s+(?:and|or|to|y|e)\s+)\d0s)*\b"
    r"|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia|stil)\b"
    r"|\d{1,2}\s*[点點時时시]\s*\d{1,2}\s*[分분]", re.I)
_HALF_MINUTE = re.compile(
    rf"(?<!{_L})(?<!and a )(?<!and-a-)(?<!und eine )"
    rf"(?:half[\s-]+a[\s-]+minute|half[\s-]+minute|halbe[nr]?\s+minute|halbminütig{_L}*|demie?[\s-]minute"
    rf"|(?<!\by )medio\s+minuto|(?<!\be )meio\s+minuto|пол[\s-]?минуты|полуминутн{_L}*)(?!{_L})", re.I)
_MIN_SEC = re.compile(rf"(?<![^\W_])(?<![.,])(\d{{1,2}})\s*m\s*(\d{{1,2}})\s*s(?!{_L})", re.I)
# A full-width comma, or a colon, after a title or a shape that ends in a figure ("速度与激情7，30秒", "EP3：40秒", "16:9，30秒")
# gets a space, so it is no part of a number. Not where it may be one: "1，40分", "1．5分", a clock ("1：30", "7:10分",
# "片长1:30分钟") and "1:40秒".
_WIDE_COMMA = re.compile(
    rf"，(?!\d\d\s*(?:[分분]|min))|(?<=\d\d)，|(?<=[:：]\d)，|(?:(?<={_L}\d)|(?<={_L}\s\d))，(?=10)"
    r"|(?<!\d)．|(?<=\d{4})．|．(?=\d\d\s*[秒초s])")
_TITLE = r"[^\W\d_长長度约約]"
_TITLE_1 = rf"(?<={_TITLE}\d)|(?<={_TITLE}\d\d)"
_TITLE_END = rf"(?:{_TITLE_1}|(?<={_TITLE}\s\d)|(?<={_TITLE}\s\d\d)|(?<=[:：]\d)|(?<=[:：]\d\d))"
_TITLE_COLON = re.compile(
    r"(?<=\d)[:：](?=\d(?![\d:：]))|(?<=\d{4})[:：](?=\d)|(?<=\d)：(?=\d+\s*[秒초s])"
    rf"|{_TITLE_END}(?:[:：](?=\d+\s*(?:[秒초]|分[钟鐘間]))|：(?=\d+\s*[分분]))"
    rf"|(?:{_TITLE_1})[:：](?=\d+\s*[ms]|\d[:：])")
_RU_ADJECTIVE = re.compile(rf"(?<!{_L})({_ATOM}|одно)(?=(?:минутн|секундн))", re.I)


def _german(m: re.Match[str]) -> str:
    hundreds, ones, tens, teens, one_and_half, hundred, digit, half = m.groups()
    if one_and_half:
        return "1.5"
    if hundred:
        return "100"
    if digit:
        return f"{_DE_ONES[digit.lower()]}{'.5' if half else ''}"
    rest = _DE_TEENS[teens.lower()] if teens else _DE_TENS[tens.lower()] + (_DE_ONES[ones.lower()] if ones else 0)
    return str((100 if hundreds else 0) + rest)


def _korean(m: re.Match[str]) -> str:
    hundred, tens, ten, ones, only, only_ones, one, digit = m.groups()
    if ten:
        return str((100 if hundred else 0) + _KO.get(tens, 1) * 10 + _KO.get(ones, 0))
    if only:
        return str(100 + _KO.get(only_ones, 0))
    return str(_KO[one or digit])


def _in_figures(brief: str) -> str:
    """The brief with its number words before a unit as digits, and halves of a minute in seconds."""
    text = re.sub(r"(\d)\s*½", r"\1.5", brief).replace("½", "0.5")
    text = re.sub("[^，．：]+", lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = unicodedata.normalize("NFKC", _TITLE_COLON.sub(r"\g<0> ", _WIDE_COMMA.sub(r"\g<0> ", text)))
    text = re.sub(r"(\d)\s+1/2(?![\d/])", r"\1.5", text)
    text = re.sub(r"(?<![\d/.,])1/2(?![\d/])", "0.5", text)
    text = _MIN_SEC.sub(r"\1 min \2 s", _NOT_LENGTH.sub(" ", text))
    text = _KO_WORD.sub(_korean, _DE_WORD.sub(_german, text))
    text = re.sub("半分[钟鐘]", "30秒", _HALF_MINUTE.sub("30 s", text))
    return _RU_ADJECTIVE.sub(lambda m: f"{_NUMBER_WORDS.get(m.group(0).lower(), 1)}-", text)


# ---- the film's own words ----
# Next to a short figure or a "1:30": "a 10 second teaser", "un anuncio de 10 segundos", "10秒の広告".
_FILM_WORDS = (
    "ads?|adverts?|advertisement|commercial|promo|spot|teaser|trailer|film|movie|video|sting|bumper|intro|werbung"
    "|werbespot|publicité|publicite|bande-annonce|vidéo|anuncio|comercial|tráiler|película|vídeo|anúncio|propaganda"
    f"|filme|реклам{_L}*|трейлер{_L}*|тизер{_L}*|ролик{_L}*|фильм{_L}*|видео")
_CJK_FILM_WORDS = ("広告|コマーシャル|CM|廣告|广告|광고|予告|预告|預告|예고편|トレーラー|트레일러|ティザー|티저|動画|映像|影片|视频|短片|영상"
                   "|영화")
_FILM_AFTER = re.compile(
    rf"[\s-]*(?:(?!(?:shots?|clips?)(?!{_L})){_L}+\s+)?(?:{_FILM_WORDS})(?!{_L})|[の的장짜리]*\s*(?:{_CJK_FILM_WORDS})", re.I)
_FILM_BEFORE = re.compile(rf"(?<!{_L})(?:{_FILM_WORDS})\s+(?:(?:of|von|mit|de|на|в)\s+)?$", re.I)
_ENDS_THERE = re.compile(
    rf"\s*(?:$|[.,;:!?)]|(?:for|about|with|für|über|mit|pour|sur|avec|para|sobre|con|com|для|про|о)(?!{_L}))", re.I)
# The length of each shot, however long: "20 second clips", "four shots of 20 seconds", "30 seconds each".
_SHOT_WORDS = (f"shots|clips|scenes|takes|einstellungen|szenen|plans|planos|tomas|escenas|cenas|шот{_L}*|кадр{_L}*"
               f"|план{_L}*|сцен{_L}*")
_SHOTS_AFTER = re.compile(
    rf"[\s-]*(?:{_SHOT_WORDS}|each|per|jeweils|chacun{_L}*|cada)(?!{_L})|\s*(?:ずつ|の(?:カット|ショット)|的(?:镜头|鏡頭)|씩|(?:짜리\s*)?(?:컷|샷))", re.I)
_SHOTS_BEFORE = re.compile(rf"(?<!{_L})(?:{_SHOT_WORDS})\s+(?:of|von|à|de|по)\s+$", re.I)

# ---- "1:30" ----
_CLOCK = re.compile(
    rf"{_START}(\d{{1,2}})(?:\s*:|\s*['’′]\s*(?=[0-5]\d))([0-5]\d)(?:\s*(?:''|’’|′′|[\"”]))?(?![^\W_]|:)"
    rf"(\s*(?:minutes?|mins?|minuten?|minutos?|минут{_L}*|мин)(?!{_L}))?", re.I)
_NO_CLOCK = re.compile(
    rf"\s*(?:s(?:ec(?:ond)?s?)?(?!{_L})|[ap]\.?\s?m\b|uhr|o'clock|h\b|in the (?:morning|afternoon|evening)|에(?!{_L}))", re.I)
_LENGTH_CUE = re.compile(
    rf"(?:(?<!{_L})(?:runs?|lasts?|running(?: time)?|runtime|length|duration|dauert|länge|laufzeit|dure|durée|dura"
    rf"|duración|duração|длительность|длина|длится|продолжительность)[\s:=]+(?:(?:of|for|is|de|von)\s+)?"
    rf"|(?:長さ|尺|时长|時長|长度|長度|길이|분량)[はが是는은:\s]*"
    rf"|(?<!{_L})(?:{_FILM_WORDS})[\s,:(–-]+(?:(?:of|von|mit|de|на|в)\s+)?|(?:{_CJK_FILM_WORDS})[\s,、:(]*)$", re.I)


def _clocks_in_seconds(text: str) -> str:
    """"1:30" (also 1'30") where it is said of the film is written in seconds; elsewhere it is a time of day or a shape."""

    def seconds(m: re.Match[str]) -> str:
        minutes, rest, unit = m.groups()
        before, after = text[:m.start()], text[m.end():]
        shape = int(minutes) in (9, 10) and len(minutes) == len(str(int(minutes))) and 16 <= int(rest) <= 21
        alone = re.search(r"(?:^|[,;:(–—-]|\n)\s*$", before) and re.match(r"\s*[.)]?\s*$", after)
        said = (unit or alone or re.match(rf"[\s-]*(?:long|lang)(?!{_L})", after, re.I) or _FILM_AFTER.match(after)
                or (_LENGTH_CUE.search(before) and (_ENDS_THERE.match(after) or re.match(r"\s*[、。はで]", after))))
        return f"{int(minutes) * 60 + int(rest)} s" if said and not shape and not _NO_CLOCK.match(after) else " "

    return _CLOCK.sub(seconds, text)


# ---- a figure and its unit ----
_SECONDS = rf"seconds?|secs?|s|sekunden?|sek|sekündig{_L}*|secondes?|segundos?|seg|секунд{_L}*|сек"
_MINUTES = rf"minutes?|mins?|minuten?|minütig{_L}*|minutos?|минут{_L}*|мин"
_HOURS = rf"hours?|hrs?|h|stunden?|heures?|horas?|час{_L}*"
# "三分之一", "三分の一" and "3분의 1" are a third, "一分一秒" is every moment, "1分間に30回" a rate.
_CJK_UNITS = (r"秒|分钟|分鐘|分間(?!に\s*\d)|分(?!之|間に\s*\d|の[一二三四五六七八九\d]|一秒)|초|분(?!의\s*[\d일이삼사오])|小时|小時|時間|시간")
# Digits may follow a CJK letter ("一个1分钟"); number words stand alone.
_NUMBER = rf"{_START}[0-9]+(?:[.,][0-9]+)?|(?<![^\W_]){_SPELLED}"
_HALF = (r"[\s-]+(?:and[\s-]+a[\s-]+(?:half|quarter)|et[\s-]+(?:demie?|(?:un[\s-]+)?quart)"
         r"|y[\s-]+(?:medi[oa]|(?:un[\s-]+)?cuarto)|e[\s-]+(?:mei[oa]|(?:um[\s-]+)?quarto)|с[\s-]+половиной)"
         rf"(?!{_L})")
_CJK_HALF = rf"半[钟鐘]?|\s*반(?=[\W\d_]|$|짜리|의|동안|정도|길이|분량)"
_LENGTH = re.compile(
    rf"({_NUMBER})({_HALF})?(?:[\s-]*({_SECONDS}|{_MINUTES}|{_HOURS})(?!{_L})({_HALF})?|\s*({_CJK_UNITS})({_CJK_HALF})?)"
    rf"|({_HAN_NUMBER})\s*({_CJK_UNITS})({_CJK_HALF})?|(?<!{_L})(minute|minuto|минут[ау])({_HALF})", re.I)
_MINUTE = re.compile(rf"(?:{_MINUTES}|分钟|分鐘|分間|分|분)$", re.I)
_HOUR = re.compile(rf"(?:{_HOURS}|小时|小時|時間|시간)$", re.I)
# What goes on after the minutes: "30 seconds", "and 30 s", "30秒", or the bare "30" of "1 min 30".
_AND = r"(?:(?:and|und|et|y|e|и)[\s-]+|[と零又]\s*)?"
_PART = rf"([0-9]{{1,2}}(?:[.,][0-9]+)?|{_SPELLED}|[一二三四五六七八九十]{{1,3}})"
_SECONDS_NEXT = re.compile(rf"[\s,-]*{_AND}{_PART}[\s-]*(?:(?:{_SECONDS})(?!{_L})|[秒초])", re.I)
_MINUTES_NEXT = re.compile(rf"[\s,-]*{_AND}{_PART}[\s-]*(?:(?:{_MINUTES})(?!{_L})|[分분])", re.I)
_BARE_NEXT = re.compile(rf"[\s-]*{_AND}([0-5][0-9]|{_SPELLED})(?!(?![の的])[^\W_]|[%°]|[.,:x×/]\s*\d)", re.I)
_OF_NEXT = re.compile(r"\s*(?:de|of)\s|[の的]")
_POINT_BEFORE = re.compile(rf"(?<!{_L})(?:point|comma|komma|virgule|coma|vírgula|целых)\s+$", re.I)


def _amount(text: str) -> float | None:
    if text[0].isdigit():
        return float(text.replace(",", "."))
    return _han_number(text) if text[0] in "一二两兩三四五六七八九十百零" else _spelled_number(text)


def film_seconds(brief: str) -> float | None:
    """The film length the brief asks for, in seconds, or None when it names none or none for certain: the largest one,
    so a shot's length never wins, and one under 15 s only where it is said of the film itself."""
    text = _clocks_in_seconds(_in_figures(brief or ""))
    best: float | None = None
    pos = 0
    while m := _LENGTH.search(text, pos):
        number, half_mid, latin, half_latin, cjk, half_cjk, han, han_unit, half_han, bare_unit, half_bare = m.groups()
        unit = latin or cjk or han_unit or bare_unit
        half = half_mid or half_latin or half_cjk or half_han or half_bare
        figure = number or han
        minutes = _MINUTE.match(unit)
        before, end = text[:m.start()], m.end()
        pos = end
        if _HOUR.match(unit):
            if _MINUTES_NEXT.match(text[end:]):
                return None  # a film of hours is not made here
            continue
        amount = 1 if figure is None else _amount(figure)
        # "two hundred seconds", "one point five minutes", "1.30 min", which is 1:30 to some and 1.3 to others, and
        # "7,30秒", where the comma may end a title.
        unsure = (re.search(r"[.,](?!25|50|75)\d\d$" if minutes else r",\d\d$", figure or "")
                  or (cjk and "," in (figure or "")))
        if amount is None or _POINT_BEFORE.search(before) or unsure:
            return None
        seconds = (amount + (0 if not half else 0.25 if re.search("quart|cuarto", half, re.I) else 0.5)) * (60 if minutes else 1)
        more = False
        if minutes and not half:
            rest = text[end:]
            if rest.startswith(".") and unit.lower() in ("min", "мин"):
                rest = " " + rest[1:]
            named = _SECONDS_NEXT.match(rest)
            following = named or _BARE_NEXT.match(rest)
            if following:
                tail = rest[following.end():]
                said = not _SHOTS_AFTER.match(tail) if named else (
                    _ENDS_THERE.match(tail) or _OF_NEXT.match(tail) or _FILM_AFTER.match(tail))
                part = _amount(following.group(1))
                if said and part is not None and part < 60:
                    seconds += part
                    pos = end = end + following.end()
                    more = True
        seconds = float(math.floor(seconds + 0.5))
        after = text[end:]
        if _SHOTS_AFTER.match(after) or _SHOTS_BEFORE.search(before):
            continue
        # "七分" is also seven tenths: with a Han numeral a bare 分 is a minute only where the film is named.
        if han and unit == "分" and not half and not more and not re.match("[の的間]", after) and not _FILM_AFTER.match(after):
            continue
        if seconds < 2 or (best is not None and seconds <= best):
            continue
        of_film = _FILM_AFTER.match(after) or (_FILM_BEFORE.search(before) and _ENDS_THERE.match(after))
        if seconds >= _MIN_FILM_SECONDS or of_film:
            best = seconds
    return best
