/**
 * The film's name from its brief (D0230, ST-15): the first text in quotes, a title the brief gives ("a film called The
 * Last Light", "Title: ..."), else a short name from what the film is about. An opening that only says what is being
 * made ("A 20 second trailer about", "Ein 20-Sekunden-Trailer über", "20秒の予告編") is skipped: it is a description,
 * and the film's name is what a title card shows. No model and no React.
 *
 * `isDescription` mirrors `is_description` in `backend_service/storyboard/brief_name.py`; both are held to
 * `tests/fixtures/brief_name_cases.json`. The word lists are in the app's languages, matched in lower case.
 */

/** A project name is one line of at most this many characters (`Line` in the backend's models). */
export const NAME_MAX = 200;
/** Words of the brief that name the project when it has no quoted title. */
const NAME_WORDS = 6;
/** A name is six words, or up to this many when that is what it takes to reach the end of a phrase. */
const NAME_REACH = 9;
/** Characters of a name in Chinese, Japanese or Korean. */
const NAME_CHARS = 24;
/** Sentences of a brief read for its story. */
const SENTENCES = 6;

const list = (source: string) => new RegExp(`^(?:${source})$`, "u");

/** What is being made. */
const NOUN = list(
  "trailers?|teasers?|films?|movies?|videos?|clips?|adverts?|advertisements?|ads?|commercials?|promos?|reels?|shorts?|loops?|spots?|animations?|montage|documentary|explainer"
  + "|\\p{L}+(?:trailer|film|video|werbung|spot)s?|werbung|vorschau|dokumentation|annonce|vidéos?|métrages?|publicités?|pub|documentaire"
  + "|tráiler|avance|películas?|corto|cortometraje|vídeos?|anuncio|documental|animación|filmes?|curta|metragem|anúncio|comercial|documentário|animação|videoclipe?"
  + "|трейлер\\p{L}*|тизер\\p{L}*|\\p{L}*фильм\\p{L}*|\\p{L}*ролик\\p{L}*|видео|реклам[аы]|клип\\p{L}*|короткометражк\\p{L}*|анимаци\\p{L}*",
);
/** Kinds of film whose word means something else too ("A quiet spot", "Loop"): not enough on their own. */
const VAGUE = list("reels?|shorts?|loops?|spots?|montage|corto|curta|avance|pub");
const UNIT = list(
  "\\d+(?:[.,]\\d+)?(?:s|secs?|m|mins?)|secs?|seconds?|mins?|minutes?|sekunden?|minuten?|\\p{L}*(?:sekündig|minütig)\\p{L}*|secondes?|segundos?|minutos?|\\p{L}*секунд\\p{L}*|\\p{L}*минут\\p{L}*|сек|мин",
);
const NUMBER = list(
  "\\d+(?:[.,:]\\d+)?|one|two|three|four|five|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|half|zwei|drei|zehn|fünfzehn|zwanzig|dreißig|sechzig|halbe"
  + "|deux|trois|dix|quinze|vingt|trente|soixante|demie?|dos|tres|diez|quince|veinte|treinta|sesenta|medio|dois|duas|três|dez|vinte|trinta|sessenta|meio"
  + "|две|два|три|десять|пятнадцать|двадцать|тридцать",
);
/** Its shape and its kind in one word. */
const LOOK = list(
  "short|long|quick|brief|little|vertical|horizontal|square|portrait|landscape|widescreen|hd|uhd|\\d+k|\\d+p|\\d+x\\d+|animated|cinematic|epic|music|lyric|feature|promotional|product|social|media"
  + "|kurz\\p{L}*|lang\\p{L}*|vertikal\\p{L}*|quadratisch\\p{L}*|animiert\\p{L}*|filmisch\\p{L}*|courte?|longue|petite?|verticale|carrée?|animée?|bande|corta|curto|longo|largo|breve|cuadrad[oa]|quadrad[oa]|animad[oa]"
  + "|коротк\\p{L}*|длинн\\p{L}*|вертикальн\\p{L}*|квадратн\\p{L}*|рекламн\\p{L}*|музыкальн\\p{L}*|анимационн\\p{L}*",
);
/** Articles, requests ("make me a") and joining words: never a name on their own. */
const SMALL = list(
  "an?|the|this|my|our|i|we|me|us|please|make|create|give|produce|generate|want|need|would|like|to|of|in|for|with|and|at|by"
  + "|ein|eine[nmrs]?|der|die|das|den|dem|ich|wir|mir|uns|bitte|mache?|erstelle?|möchte|will|brauche|von|mit|im|auf|und|als"
  + "|une?|les?|la|l|d|du|des?|en|et|je|nous|moi|fais|faites|crée|créez|veux|voudrais|una|el|los|las|haz|hazme|crea|quiero|necesito|del|con|y"
  + "|uma?|os?|as?|faça|crie|quero|preciso|d[oa]|em|com|e|сделай|сделайте|создай|создайте|хочу|нужен|нужна|нужно|мне|на|в|и|с",
);
const INDEFINITE = list("an?|ein|eine[nmrs]?|une?|una|uma?");
/** In these languages the words that describe a noun follow it. */
const ROMANCE = list("une?|una|uma?");
const DEFINITE = list("the|le|la|les|el|los|las|der|die|das|os?");
/** German nouns have capitals in any sentence, so there capitals do not make a title. */
const GERMAN = list("ein|eine[nmrs]?|sekunden?|minuten?|kurz\\p{L}*|über");

/** Words that open what the film is about, after what is being made. */
const TOPIC = /^(?:about|on|for|of|where|in which|(?:that|which) (?:follows|shows|is about)|showing|following|featuring|starring|based on|über|von|für|in dem|in der|rund um|sur|pour|où|dans lequel|dans laquelle|à propos de|de|sobre|para|donde|en el que|en la que|acerca de|onde|em que|no qual|na qual|для|где|в котором|в которой)(?=\s|$)/u;
/** Russian and its like put the noun in another case after these, so the word stays: "О лисе, которая крадёт луну". */
const TOPIC_KEPT = /^(?:обо?|о|про)(?=\s|$)/u;
/** Words that open what is in the film or how it is made. */
const HOW = /^(?:with|in|at|from|by|that|which|who|mit|im|avec|en|dans|qui|con|que|com|em|с|в|на|котор\p{L}+)(?=\s|$)/u;
const HAS = /^(?:with|mit|avec|con|com)\s+/u;
/** The owner's wishes for the film, not its story: "The title at the end", "One lead in every shot", "1080p". */
const WISH = /(?:^|[^\p{L}\p{N}])(?:shots?|scenes?|characters?|score|music|soundtrack|titles?|voice(?:-?over)?|narrator|camera|captions?|subtitles|style|looks?|mood|tone|light(?:ing)?|colou?rs?|format|text|\d+[pk]|musik|titel|figur(?:en)?|szenen?|einstellung(?:en)?|stimme|untertitel|musique|titre|personnages?|plans?|voix|música|títulos?|personajes?|personage[mn]s?|planos?|voz|музык\p{L}*|титр\p{L}*|названи\p{L}*|персонаж\p{L}*|кадр\p{L}*|голос\p{L}*)(?=[^\p{L}\p{N}]|$)|音楽|タイトル|字幕|カット|音乐|音樂|标题|標題|镜头|鏡頭|음악|제목|자막|장면/u;

/** Chinese, Japanese and Korean: patterns instead of word lists, as there are no spaces to split on. */
const CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/u;
/** Never the end of a title: an advert, a trailer. */
const C_ADVERT = /(?:広告|广告片?|廣告片?|광고|予告編|预告片|預告片|예고편|宣传片|宣傳片)$/u;
const C_NOUN = "(?:予告編|予告|トレーラー|ティザー|短編映画|映画|短編|動画|ビデオ|ムービー|CM|広告|アニメ|映像|预告片|預告片|预告|預告|宣传片|宣傳片|微电影|微電影|短片|影片|视频|視頻|电影|電影|广告片?|廣告片?|动画片?|動畫片?|예고편|트레일러|티저|단편 ?영화|영화|단편|동영상|영상|비디오|광고|애니메이션|뮤직비디오)+";
const C_LENGTH = "(?:[约約] ?|약 ?)?[\\d一二三四五六七八九十两兩半]+ ?(?:秒钟|秒鐘|秒間|秒|分钟|分鐘|分間|分|초|분)(?:짜리)?";
const C_LOOK = "(?:短い|縦型の?|横型の?|竖屏的?|豎屏的?|横屏的?|短的?|짧은|세로|가로)";
const C_ASK = "[请請]?(?:帮我|幫我)?(?:制作|製作|做|拍|生成|创建|創建)?(?:一[部支段个個条條])?";
const C_MADE = `(?:(?:${C_LOOK}|${C_LENGTH})[的の ]*)*${C_NOUN}`;
const C_TIMED = `${C_LENGTH}[的の ]*(?:${C_LOOK} ?)?${C_NOUN}`;
const C_DONE = "(?:を作って(?:ください)?|を作成|を|です|[를을] 만들어 ?(?:줘|주세요))?";
const C_ONLY = new RegExp(`^${C_ASK}(?:${C_MADE}|${C_LENGTH})${C_DONE}$`, "u");
/** The topic comes first: "月を盗むキツネについての20秒の予告編", "关于狐狸偷月亮的20秒预告片", "여우에 대한 20초 예고편". */
const C_TOPIC = [
  new RegExp(`^${C_ASK}(?:关于|關於|讲述|講述)(.+?)的${C_MADE}$`, "u"),
  new RegExp(`^(.+?)(?:についての?|に関する|を描[くい]た?)${C_MADE}${C_DONE}$`, "u"),
  new RegExp(`^(.+?)(?:에 대한|에 관한|[을를] 다룬|[을를] 그린) ?${C_MADE}${C_DONE}$`, "u"),
  new RegExp(`^${C_ASK}(.+?)(?:的|の|의) ?${C_TIMED}${C_DONE}$`, "u"),
];
/** "讲述一只狐狸偷走月亮的故事": the telling words around a story. */
const C_TELLING = /^(?:关于|關於|讲述|講述|讲的是|講的是)|(?:的故事|の物語|の話| ?이야기)$/gu;

const oneLine = (text: string) => text.replace(/\s+/g, " ").trim().slice(0, NAME_MAX).trim();
const bare = (text: string) => text.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
/** A word's parts: "one-minute", "20-Sekunden-Trailer", "bande-annonce", "d'animation". */
const partsOf = (word: string) => bare(word).split(/[-'’]/).filter(Boolean);
const wordsOf = (text: string) => oneLine(text).split(" ").filter((word) => bare(word));
const ofKinds = (word: string, ...kinds: RegExp[]) => partsOf(word).some((part) => kinds.some((kind) => kind.test(part)));
const isPlain = (word: string) => partsOf(word).every((part) => [NOUN, UNIT, NUMBER, LOOK, SMALL].some((kind) => kind.test(part)));
const lastPart = (word: string) => partsOf(word).pop() ?? "";
const endsPhrase = (word: string) => /[,.;:!?)]$/.test(word);

interface Opening {
  /** Words up to the end of what is being made. */
  end: number;
  /** It says more than the kind of film ("a puppet fantasy film"), so it can still name the project. */
  says: boolean;
  /** What the film is about, from the words after it; empty when they do not say. */
  story: string;
}

/** The opening ends after `end` words when a joining word, a comma or nothing follows. */
function endingAt(words: string[], end: number, says: boolean): Opening | null {
  const rest = words.slice(end).join(" ");
  const low = rest.toLowerCase();
  if (!rest) return { end, says, story: "" };
  if (TOPIC_KEPT.test(low)) return { end, says, story: rest };
  const topic = TOPIC.exec(low);
  if (topic) return { end, says, story: rest.slice(topic[0].length).trim().replace(/^(?:einen|einem|einer|eines|den|dem)\s+/iu, "") };
  if (HOW.test(low)) return { end, says, story: HAS.test(low) && !WISH.test(low) ? rest.replace(/^\S+\s+/, "") : "" };
  if (!endsPhrase(words[end - 1])) return null;
  return { end, says, story: /^(?:der|die|das)\s/u.test(low) ? "" : rest };
}

/** What is being made, when the words open with it; null when they are about something else. */
function opening(words: string[]): Opening | null {
  const first = bare(words[0] ?? "");
  let end = 0;
  let made = false;
  for (let i = 0; i < words.length && isPlain(words[i]); i += 1) {
    if (ofKinds(words[i], NOUN, UNIT, NUMBER, LOOK)) end = i + 1;
    if (ofKinds(words[i], NOUN, UNIT)) made = true;
    if (endsPhrase(words[i])) break;
  }
  if (words.length === 1 && VAGUE.test(first)) return null;
  const found = made ? endingAt(words, end, false) : null;
  if (found) return found;
  // "A tense puppet fantasy film for ...", "Tea shop advert": other words before the kind of film, all in small letters.
  if (!DEFINITE.test(first)) {
    const open = INDEFINITE.test(first) || NUMBER.test(first);
    for (let i = 1; i < Math.min(words.length, NAME_REACH) && !endsPhrase(words[i - 1]); i += 1) {
      const kind = lastPart(words[i]);
      if (NOUN.test(kind) && !VAGUE.test(kind) && (open || !/\p{Lu}/u.test(words[i]))) {
        const titled = endingAt(words, i + 1, true);
        if (titled) return titled;
      }
      if ([TOPIC, TOPIC_KEPT, HOW].some((follows) => follows.test(bare(words[i])))) break;
    }
  }
  // "Un film tendu sur ...": in these languages they come after it.
  if (made && ROMANCE.test(first)) {
    for (let i = end + 1; i <= Math.min(words.length, end + 3); i += 1) {
      const described = endingAt(words, i, true);
      if (described) return described;
    }
  }
  // "30 second fox chase": the length describes what comes after it. "Two minutes to midnight" does not.
  const length = /^(?:an?\s+)?(?:\d+[\s-]?(?:s|secs?|second|mins?|minute)|(?!one)\p{L}+[\s-](?:second|minute))(?=\s)/u.exec(words.join(" ").toLowerCase());
  if (made && length) {
    const at = wordsOf(length[0]).length;
    return { end: at, says: false, story: words.slice(at).join(" ") };
  }
  return null;
}

/** Written as a title: every word but the small ones has a capital ("A Film About Coffee"). */
function inCapitals(words: string[]): boolean {
  if (words.some((word) => GERMAN.test(bare(word))) || words.every(isPlain)) return false;
  const main = words.slice(1).filter((word) => !SMALL.test(bare(word)));
  return main.length >= 2 && main.every((word) => /^[^\p{L}\p{N}]*[\p{Lu}\p{N}]/u.test(word));
}

/** Whether a name only says what is being made ("A 20 second trailer", "Tea shop advert"), so no card should show it. */
export function isDescription(name: string): boolean {
  const text = oneLine(name).replace(/[\s.。!！]+$/u, "");
  if (CJK.test(text)) return C_ONLY.test(text) || C_ADVERT.test(text) || C_TOPIC.some((topic) => topic.test(text));
  const words = wordsOf(text);
  return words.length > 0 && !inCapitals(words) && opening(words) !== null;
}

// Straight and curly double quotes, guillemets, German and corner quotes hold a title. Single quotes do too, but only
// around whole words, so an apostrophe ("the 80's", "the hero's sword") never opens one, nor does a lone letter
// ("fish 'n' chips").
const QUOTED = [
  /"([^"\n]+)"/,
  /“([^”\n]+)”/,
  /„([^“”\n]+)[“”]/,
  /«([^»\n]+)»/,
  /《([^》\n]+)》/,
  /『([^』\n]+)』/,
  /「([^」\n]+)」/,
  /(?:^|[\s(])‘([^’\n]{2,})’(?=$|[\s).,;:!?])/,
  /(?:^|[\s(])'([^'\n]{2,})'(?=$|[\s).,;:!?])/,
];
const LABELLED = /(?:^|[.。\n]\s*)(?:(?:working )?title|titel|titre|título|название|タイトル|标题|標題|片名|제목)\s*[:：]\s*([^\n.。!?！？;；]+)/iu;
/** "a film called The Last Light": the words with capitals after it, with the small words between them. */
const CALLED = /\p{L}[\s,]+(?:called|titled|entitled|namens|mit dem Titel|intitulée?|titulad[oa]|intitulad[oa]|llamad[oa]|chamad[oa]|под названием)\s+((?:\p{Lu}|\d)[^\s,.;:!?]*(?:\s+(?:\p{Ll}{1,3}\s+){0,2}(?:\p{Lu}|\d)[^\s,.;:!?]*)*)/u;

/** The title the brief gives, in quotes or by name; null when it gives none. */
export function givenTitle(brief: string): string | null {
  let first: { at: number; text: string } | null = null;
  for (const pattern of QUOTED) {
    const match = pattern.exec(brief);
    const text = match ? oneLine(match[1]) : "";
    if (match && text && (first === null || match.index < first.at)) first = { at: match.index, text };
  }
  if (first) return first.text;
  const labelled = LABELLED.exec(brief);
  if (labelled) return oneLine(labelled[1]) || null;
  // A character is called something too ("a fox called Rusty"), so the word before it has to be the film.
  const called = CALLED.exec(brief);
  if (!called) return null;
  const before = wordsOf(brief.slice(0, called.index + 1)).pop() ?? "";
  return NOUN.test(lastPart(before)) ? oneLine(called[1]) : null;
}

// Words that start the next part of a sentence: a longer opening is cut before one ("Rain on a tin roof at night" is
// "Rain on a tin roof"). A name never ends on one of these or on an article.
const LINKS = new Set([
  "of", "for", "in", "on", "at", "by", "to", "from", "with", "without", "about", "and", "or", "but", "that", "which", "who", "where", "when",
  "while", "as", "into", "over", "under", "after", "before",
]);
const ARTICLES = new Set(["a", "an", "the", "is", "are", "its", "his", "her", "my", "our", "their"]);

/** The opening words as a name that does not stop in the middle of a phrase. */
function openingName(said: string[]): string {
  // After two words or more, the end of a clause ends the name; after three, so does a comma.
  const stop = said.findIndex((word, i) => (i >= 1 && /[.;:!?]$/.test(word)) || (i >= 2 && word.endsWith(",")));
  let kept = stop < 0 ? said : said.slice(0, stop + 1);
  if (kept.length > NAME_WORDS) {
    // Too long for a name: cut before the last linking word in reach ("Two robots fall in love | on a rooftop").
    let cut = 0;
    for (let i = 3; i < Math.min(kept.length, NAME_REACH); i += 1) if (LINKS.has(bare(kept[i]))) cut = i;
    if (cut || kept.length > NAME_REACH) kept = kept.slice(0, cut || NAME_WORDS);
  }
  while (kept.length > 1 && (LINKS.has(bare(kept[kept.length - 1])) || ARTICLES.has(bare(kept[kept.length - 1])))) kept = kept.slice(0, -1);
  return kept.join(" ");
}

const trimEnd = (name: string) => name.replace(/[\s.,;:!?。、，！？；：]+$/u, "") || name;
const capital = (name: string) => name.charAt(0).toUpperCase() + name.slice(1);

/** The first part of a Chinese, Japanese or Korean sentence that tells the story. */
function storyInCjk(sentence: string, later: boolean): string {
  for (const part of sentence.split(/[，、,]\s*/u).map((piece) => piece.trim()).filter(Boolean)) {
    if (C_ONLY.test(part)) continue;
    const topic = C_TOPIC.map((pattern) => pattern.exec(part)?.[1]).find(Boolean);
    const story = (topic ?? part).replace(C_TELLING, "").trim();
    if (!story || ((later || part !== sentence) && !topic && WISH.test(part))) continue;
    if (story.length <= NAME_CHARS) return story;
    const cut = story.slice(0, NAME_CHARS);
    return cut.includes(" ") ? cut.slice(0, cut.lastIndexOf(" ")) : cut;
  }
  return "";
}

/**
 * The project's name: the title the brief gives, else a short neutral name from the first words that tell the story,
 * cut where a clause ends or a linking word starts the next part, never ending on "a", "for" or the like. A brief that
 * only says what is being made keeps those words as its name (`isDescription` then keeps it off the title cards).
 */
export function briefName(brief: string): string {
  const title = givenTitle(brief);
  if (title) return title;
  // A line break ends a sentence unless a comma came before it; a figure's point or colon ("1.5", "16:9") does not.
  const sentences = brief.replace(/([^,\s])[^\S\n]*\n\s*/g, "$1. ").replace(/\s+/g, " ")
    .replace(/([.;:!?]) |([。！？；：]) ?| [–—-] /gu, "$1$2\n").split("\n").filter((part) => bare(part));
  for (const [index, sentence] of sentences.slice(0, SENTENCES).entries()) {
    if (CJK.test(sentence)) {
      const story = storyInCjk(sentence.replace(/[.!?;:。！？；：\s]+$/u, ""), index > 0);
      if (story) return oneLine(story);
      continue;
    }
    const words = wordsOf(sentence);
    let found = inCapitals(words) ? null : opening(words);
    let from = words;
    if (found?.story) {
      from = wordsOf(found.story);
      const inner = opening(from); // "a trailer for a puppet fantasy film"
      if (!inner) return oneLine(capital(trimEnd(openingName(from))));
      if (inner.story) return oneLine(capital(trimEnd(openingName(wordsOf(inner.story)))));
      found = inner;
    }
    if (found) {
      if (found.says) return oneLine(capital(trimEnd(from.slice(0, found.end).join(" "))));
    } else if (!words.every(isPlain) && (index === 0 || !WISH.test(sentence.toLowerCase()))) {
      const name = trimEnd(oneLine(openingName(words)));
      return index > 0 ? capital(name) : name;
    }
  }
  const said = wordsOf(brief);
  return trimEnd(oneLine(said.length ? openingName(said) : brief.trim().split(/\s+/).slice(0, NAME_WORDS).join(" ")));
}
