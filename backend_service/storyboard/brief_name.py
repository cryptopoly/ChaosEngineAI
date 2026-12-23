"""Whether a film's name only says what is being made ("A 20 second trailer", "Tea shop advert"): such a name is a
description from the brief, not a title, so no title card is turned on for it (ST-15, ``plan_ops._brief_cards``) and
Export asks for a title (``guide.title_ask``).

Mirrors ``isDescription`` and ``givenTitle`` in ``src/features/storyboard/briefName.ts``, which also names a new film
from its brief; both are held to ``tests/fixtures/brief_name_cases.json``. The word lists are in the app's languages, matched in
lower case; ``@`` stands for a letter."""

from __future__ import annotations

import re

_REACH = 9  # words read for what is being made


def _list(source: str) -> re.Pattern[str]:
    return re.compile(rf"^(?:{source})$".replace("@", r"[^\W\d_]"))


def _opens(source: str) -> re.Pattern[str]:
    return re.compile(rf"^(?:{source})(?=\s|$)".replace("@", r"[^\W\d_]"))


NOUN = _list(  # what is being made
    r"trailers?|teasers?|films?|movies?|videos?|clipe?s?|adverts?|advertisements?|ads?|commercials?|promos?|reels?|shorts?|loops?|spots?|animations?|montage|documentary|explainer"
    r"|@+(?:trailer|film|video|werbung|spot)s?|werbung|vorschau|dokumentation|annonce|vidéos?|métrages?|publicités?|pub|documentaire"
    r"|tráiler|avance|películas?|corto|cortometraje|vídeos?|anuncio|documental|animación|filmes?|curta|metragem|anúncio|comercial|documentário|animação|videoclipe?"
    r"|трейлер@*|тизер@*|@*фильм@*|@*ролик@*|видео|реклам[аы]|клип@*|короткометражк@*|анимаци@*")
VAGUE = _list(r"reels?|shorts?|loops?|spots?|montage|corto|curta|avance|pub")  # not enough on their own
UNIT = _list(
    r"\d+(?:[.,]\d+)?(?:s|secs?|m|mins?)|secs?|seconds?|mins?|minutes?|sekunden?|minuten?|@*(?:sekündig|minütig)@*|secondes?|segundos?|minutos?|@*секунд@*|@*минут@*|сек|мин")
NUMBER = _list(
    r"\d+(?:[.,:]\d+)?|one|two|three|four|five|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|half|zwei|drei|zehn|fünfzehn|zwanzig|dreißig|sechzig|halbe"
    r"|deux|trois|dix|quinze|vingt|trente|soixante|demie?|dos|tres|diez|quince|veinte|treinta|sesenta|medio|dois|duas|três|dez|vinte|trinta|sessenta|meio"
    r"|две|два|три|десять|пятнадцать|двадцать|тридцать")
LOOK = _list(  # its shape and its kind in one word
    r"short|long|quick|brief|little|vertical|horizontal|square|portrait|landscape|widescreen|hd|uhd|\d+k|\d+p|\d+x\d+|animated|cinematic|epic|music|lyric|feature|promotional|product|social|media"
    r"|kurz@*|lang@*|vertikal@*|quadratisch@*|animiert@*|filmisch@*|courte?|longue|petite?|verticale|carrée?|animée?|bande|corta|curto|longo|largo|breve|cuadrad[oa]|quadrad[oa]|animad[oa]"
    r"|коротк@*|длинн@*|вертикальн@*|квадратн@*|рекламн@*|музыкальн@*|анимационн@*")
SMALL = _list(  # articles, requests and joining words
    r"an?|the|this|my|our|i|we|me|us|please|make|create|give|produce|generate|want|need|would|like|to|of|in|for|with|and|at|by"
    r"|ein|eine[nmrs]?|der|die|das|den|dem|ich|wir|mir|uns|bitte|mache?|erstelle?|möchte|will|brauche|von|mit|im|auf|und|als"
    r"|une?|les?|la|l|d|du|des?|en|et|je|nous|moi|fais|faites|crée|créez|veux|voudrais|una|el|los|las|haz|hazme|crea|quiero|necesito|del|con|y"
    r"|uma?|os?|as?|faça|crie|quero|preciso|d[oa]|em|com|e|сделай|сделайте|создай|создайте|хочу|нужен|нужна|нужно|мне|на|в|и|с")
INDEFINITE = _list(r"an?|ein|eine[nmrs]?|une?|una|uma?")
ROMANCE = _list(r"une?|una|uma?")  # the words that describe a noun follow it
DEFINITE = _list(r"the|le|la|les|el|los|las|der|die|das|os?")
GERMAN = _list(r"ein|eine[nmrs]?|sekunden?|minuten?|kurz@*|über")  # every noun has a capital there
FOLLOWS = _opens(  # words that open what the film is about, what is in it or how it is made
    r"about|on|for|of|where|in which|showing|following|featuring|starring|based on|über|von|für|in dem|in der|rund um"
    r"|sur|pour|où|dans lequel|dans laquelle|à propos de|de|sobre|para|donde|en el que|en la que|acerca de|onde|em que|no qual|na qual|для|где|в котором|в которой"
    r"|обо?|о|про|with|in|at|from|by|that|which|who|mit|im|avec|en|dans|qui|con|que|com|em|с|в|на|котор@+")
JOINED = re.compile(r"^(?:à propos |acerca )?(?:du|des|del|do|da|dos|das)\s")  # "Une vidéo du chat": the word and the article are one
_LENGTH = re.compile(  # "30 second fox chase"
    r"^(?:an?\s+)?(?:\d+[\s-]?(?:s|secs?|second|mins?|minute)|(?!one)[^\W\d_]+[\s-](?:second|minute))(?=\s)")

# Chinese, Japanese and Korean: patterns, as there are no spaces to split on.
CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_C_NOUN = "(?:予告編|予告|トレーラー|ティザー|短編映画|映画|短編|動画|ビデオ|ムービー|CM|広告|アニメ|映像|ドキュメンタリー|纪录片|紀錄片|다큐멘터리|预告片|預告片|预告|預告|宣传片|宣傳片|微电影|微電影|短片|影片|视频|視頻|电影|電影|广告片?|廣告片?|动画片?|動畫片?|예고편|트레일러|티저|단편 ?영화|영화|단편|동영상|영상|비디오|광고|애니메이션|뮤직비디오)+"
# "20秒", "一分半", "1分30秒", "이십 초", "1분 반"; "이 분" alone is also "this person".
_C_NUMBER = (r"(?:\d+(?:[.,]\d+)?|[一二三四五六七八九十百两兩半]+|[일이삼사오육칠팔구]?[십백][일이삼사오육칠팔구십]*|[일삼사오육칠팔구]"
             r"|이(?= ?분 ?(?:짜리|반|[\d일이삼사오육칠팔구십]+ ?초)))")
_C_LENGTH = (rf"(?:[约約] ?|약 ?)?{_C_NUMBER} ?(?:秒钟|秒鐘|秒間|秒|分钟|分鐘|分間|分|초|분)(?:半[钟鐘]?| ?반)?"
             rf"(?: ?{_C_NUMBER} ?[秒초][钟鐘間]?)?(?:짜리)?")
_C_LOOK = "(?:短い|縦型の?|横型の?|竖屏的?|豎屏的?|横屏的?|短的?|짧은|세로|가로)"
_C_ASK = "[请請]?(?:帮我|幫我)?(?:制作|製作|做|拍|生成|创建|創建)?(?:一[部支段个個条條])?"
_C_DONE = "(?:を作って(?:ください)?|を作成|を|です|[를을] 만들어 ?(?:줘|주세요))?"
_C_MADE = f"(?:(?:{_C_LOOK}|{_C_LENGTH})[的の ]*)*{_C_NOUN}"
_C_TIMED = f"{_C_LENGTH}[的の ]*(?:{_C_LOOK} ?)?{_C_NOUN}"
_C_DESCRIPTIONS = [re.compile(source) for source in (
    f"^{_C_ASK}(?:{_C_MADE}|{_C_LENGTH}){_C_DONE}$",
    "(?:広告|广告片?|廣告片?|광고|予告編|预告片|預告片|예고편|宣传片|宣傳片)$",
    f"^{_C_ASK}(?:关于|關於|讲述|講述)(.+?)的{_C_MADE}$",
    f"^(.+?)(?:についての?|に関する|を描[くい]た?){_C_MADE}{_C_DONE}$",
    f"^(.+?)(?:에 대한|에 관한|[을를] (?:다룬|그린|담은)) ?{_C_MADE}{_C_DONE}$",
    f"^{_C_ASK}(.+?)(?:的|の|의) ?{_C_TIMED}{_C_DONE}$",
    f"^{_C_ASK}(?:关于|關於|讲述|講述)(.+)的[^的]{{1,8}}?{_C_MADE}$",
    f"^(.+?)(?:についての?|に関する|を描[くい]た?)[^、。]{{1,10}}?{_C_MADE}{_C_DONE}$",
    f"^(.+?)(?:에 대한|에 관한|[을를] (?:다룬|그린|담은)) (?:[가-힣]+ ){{1,3}}{_C_MADE}{_C_DONE}$",
)]


def _bare(word: str) -> str:
    return re.sub(r"^[\W_]+|[\W_]+$", "", word.lower())


def _parts(word: str) -> list[str]:
    """A word's parts: "one-minute", "20-Sekunden-Trailer", "bande-annonce"."""
    return [part for part in re.split(r"[-'’]", _bare(word)) if part]


def _of(word: str, *kinds: re.Pattern[str]) -> bool:
    return any(kind.match(part) for part in _parts(word) for kind in kinds)


def _plain(word: str) -> bool:
    return all(any(kind.match(part) for kind in (NOUN, UNIT, NUMBER, LOOK, SMALL)) for part in _parts(word))


def _ends_phrase(word: str) -> bool:
    return word[-1:] in ",.;:!?)"


def _ends_at(words: list[str], end: int) -> bool:
    """What is being made ends after ``end`` words: a joining word, a comma or nothing follows."""
    rest = " ".join(words[end:]).lower()
    return (end >= len(words) or _ends_phrase(words[end - 1]) or bool(FOLLOWS.match(rest))
            or bool(ROMANCE.match(_bare(words[0])) and JOINED.match(rest)))


def _says_what_is_made(words: list[str]) -> bool:
    first = _bare(words[0])
    if len(words) == 1 and VAGUE.match(first):
        return False
    end, made = 0, False
    for i, word in enumerate(words):
        if not _plain(word):
            break
        if _of(word, NOUN, UNIT, NUMBER, LOOK):
            end = i + 1
        made = made or _of(word, NOUN, UNIT)
        if _ends_phrase(word):
            break
    if made and _ends_at(words, end):
        return True
    if not DEFINITE.match(first):  # "A tense puppet fantasy film", "Tea shop advert"
        named = bool(INDEFINITE.match(first) or NUMBER.match(first))
        for i in range(1, min(len(words), _REACH)):
            if _ends_phrase(words[i - 1]):
                break
            kind = (_parts(words[i]) or [""])[-1]
            if NOUN.match(kind) and not VAGUE.match(kind) and (named or words[i] == words[i].lower()) and _ends_at(words, i + 1):
                return True
            if FOLLOWS.match(_bare(words[i])):
                break
    if made and ROMANCE.match(first) and any(_ends_at(words, i) for i in range(end + 1, min(len(words), end + 3) + 1)):
        return True  # "Un film tendu sur la mer"
    return made and bool(_LENGTH.match(" ".join(words).lower()))


def _in_capitals(words: list[str]) -> bool:
    """Written as a title: every word but the small ones has a capital ("A Film About Coffee")."""
    if any(GERMAN.match(_bare(word)) for word in words) or all(_plain(word) for word in words):
        return False
    main = [re.sub(r"^[\W_]+", "", word) for word in words[1:] if not SMALL.match(_bare(word))]
    return len(main) >= 2 and all(word[:1].isupper() or word[:1].isdigit() for word in main)


def is_description(name: str) -> bool:
    text = re.sub(r"[\s.。!！]+$", "", " ".join(name.split()))
    if CJK.search(text):
        return any(pattern.search(text) for pattern in _C_DESCRIPTIONS)
    words = [word for word in text.split(" ") if _bare(word)]
    return bool(words) and not _in_capitals(words) and _says_what_is_made(words)


# A title in quotes: straight and curly double quotes, guillemets, German and corner quotes; single quotes only around
# whole words, so an apostrophe ("the 80's", "fish 'n' chips") never opens one.
_QUOTED = [re.compile(source) for source in (
    r'"([^"\n]+)"', "\u201c([^\u201d\n]+)\u201d", "\u201e([^\u201c\u201d\n]+)[\u201c\u201d]", r"«([^»\n]+)»", r"《([^》\n]+)》",
    r"『([^』\n]+)』", r"「([^」\n]+)」", r"(?:^|[\s(])\u2018([^\u2019\n]{2,})\u2019(?=$|[\s).,;:!?])",
    r"(?:^|[\s(])'([^'\n]{2,})'(?=$|[\s).,;:!?])")]
_LABELLED = re.compile(
    r"(?:^|[.。\n]\s*)(?:(?:working )?title|titel|titre|título|название|タイトル|标题|標題|片名|제목)\s*[:：]\s*([^\n.。!?！？;；]+)", re.I)
# "a film called The Last Light": the words with capitals after it, with the small words between them. Other languages
# write only the first with one ("ein Film namens Das letzte Licht"), so there it goes on to a comma or "about".
_UPPER = r"[\dA-ZÀ-ÖØ-ÞА-ЯЁ]"
_CALLED = re.compile(
    r"[^\W\d_][\s,]+(?:(?:called|titled|entitled)"
    rf"\s+({_UPPER}[^\s,.;:!?]*(?:\s+(?:[^\W\d_A-ZÀ-ÖØ-ÞА-ЯЁ]{{1,3}}\s+){{0,2}}{_UPPER}[^\s,.;:!?]*)*)"
    r"|(?:namens|mit dem Titel|intitulée?|appelée?|titulad[oa]|intitulad[oa]|llamad[oa]|chamad[oa]|под названием)"
    rf"\s+({_UPPER}[^\s,.;:!?]*(?:\s+(?!(?:über|für|mit|sur|pour|avec|sobre|para|con|com|обо?|о|про|для|со?)\s)[^\s,.;:!?]+){{0,7}}))")


# The dot after "Mr", "Dr" or "St" ends no sentence: it is another character while a brief is read.
_TITLE_DOT = re.compile(
    r"(?<![^\W_])((?:[Mm]rs?|[Mm]s|[Mm]x|[Dd]ra?|[Ss]te?|[Pp]rof|[Ss]ra?|[Ss]rta|[Mm]t|[Ll]t|[Ss]gt|[Cc]apt|[Rr]ev|[Hh]r"
    rf"|[Mm]me|[Mm]lle|vs)(?=\.\s+[^\W\d_])|M(?=\.\s+{_UPPER}))\.")


def _one_line(text: str) -> str:
    return " ".join(text.split())[:200].strip()


def given_title(brief: str) -> str | None:
    """The title the brief gives, in quotes or by name; None when it gives none."""
    title = _title_in(_TITLE_DOT.sub("\\1\u2024", brief))
    return title and title.replace("\u2024", ".")


def _title_in(brief: str) -> str | None:
    quoted = [(m.start(), _one_line(m.group(1))) for m in (pattern.search(brief) for pattern in _QUOTED) if m]
    quoted = [found for found in quoted if found[1]]
    if quoted:
        return min(quoted)[1]
    labelled = _LABELLED.search(brief)
    if labelled:
        return _one_line(labelled.group(1)) or None
    # A character is called something too ("a fox called Rusty"), so the word before it has to be the film.
    called = _CALLED.search(brief)
    before = [word for word in brief[:called.start() + 1].split() if _bare(word)] if called else []
    return _one_line(called.group(1) or called.group(2)) if called and before and NOUN.match((_parts(before[-1]) or [""])[-1]) else None


def is_title(name: str, brief: str) -> bool:
    """Whether a card may show this name: the title the brief gives, or a name that says more than what is being made
    (a film called "The Short" is one)."""
    return not is_description(name) or _one_line(name).casefold() == (given_title(brief) or "").casefold()
