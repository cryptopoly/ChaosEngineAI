/**
 * The film length a brief states ("a 30 s ad", "90 Sekunden", "30秒の広告"), in the shipping languages (S-N, FE-3). The
 * start card, Overview and the shot suggestion all read it here. `backend_service/storyboard/brief_length.py` has the
 * same rules; both are held to `tests/fixtures/brief_length_cases.json`.
 */

/** `set_plan` takes a length of 5 to 600 s; another one named in the brief is left for the person to set. */
export const MIN_PLAN_SECONDS = 5;
export const MAX_PLAN_SECONDS = 600;
/** A shorter figure is a shot's length, unless it stands at the film's own word ("a 10 second teaser"). */
const MIN_FILM_SECONDS = 15;

// Digits work in any language; number words are English plus "one" (and a few tens) in the others, Han numerals
// ("三十秒", "一分钟") in Chinese and Japanese, German number words up to 99 ("fünfundvierzig Sekunden") and Korean Sino
// numerals before a unit ("삼십 초", "일 분") (B0190).
const NUMBER_WORDS: Record<string, number> = {
  one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  fifteen: 15, twenty: 20, thirty: 30, forty: 40, "forty-five": 45, fifty: 50, sixty: 60, ninety: 90,
  eine: 1, einer: 1, une: 1, un: 1, una: 1, um: 1, uma: 1, "одна": 1, "одну": 1, "один": 1,
  zwei: 2, deux: 2, dos: 2, dois: 2, duas: 2, "две": 2, "два": 2,
  "dreißig": 30, trente: 30, treinta: 30, trinta: 30, "тридцать": 30,
};
const SECOND_UNITS = "seconds?|secs?|s|sekunden?|sek|secondes?|segundos?|seg|секунд\\p{L}*|сек";
const MINUTE_UNITS = "minutes?|mins?|minuten?|minutos?|минут\\p{L}*|мин";
// "三分之一" and "3분의 1" are a third, "一分一秒" is every moment.
const CJK_UNITS = "秒|分钟|分鐘|分間|分(?!之|一秒)|초|분(?!의\\s*\\d)";
// Digits may follow a CJK letter ("一个1分钟"), not a Latin or Cyrillic one ("mp4s"); number words stand alone.
const NUMBER = `(?<![\\p{Script=Latin}\\p{Script=Cyrillic}\\p{N}.,])\\d+(?:[.,]\\d+)?|(?<![\\p{L}\\p{N}])(?:${Object.keys(NUMBER_WORDS).join("|")})`;
// Han numerals before a CJK unit ("三十秒", "一分钟", "九十秒"), up to 99; "十分" alone is "very".
const HAN_DIGITS: Record<string, number> = { 一: 1, 二: 2, 两: 2, 兩: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9 };
const HAN_NUMBER = "(?!十分(?![钟鐘間]))[一二两兩三四五六七八九十]{1,3}";
const LENGTH = new RegExp(
  `(${NUMBER})(?:[\\s-]*(${SECOND_UNITS}|${MINUTE_UNITS})(?![\\p{L}])|\\s*(${CJK_UNITS}))|(${HAN_NUMBER})\\s*(${CJK_UNITS})`,
  "giu",
);
const MINUTE = new RegExp(`^(?:${MINUTE_UNITS}|分钟|分鐘|分間|分|분)$`, "iu");
// Not lengths: a decade ("in the 1980s", "the '70s", "late 90s", "a 90s-style advert", "los 80s") and a time of day
// ("8点30分", "7時10分", "8시 5분").
const NOT_LENGTH =
  /\b\d{4}s\b|(?:\b(?:the|early|mid|late|los|os|años|anos|estilo)[\s-]+|['’])\d0s\b|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia|stil)\b|\d{1,2}\s*[点點時时시]\s*\d{1,2}\s*[分분]/gi;

// A film's own word next to a short figure: "a 10 second teaser", "un anuncio de 10 segundos", "10秒の広告".
const FILM_WORDS =
  "ads?|adverts?|advertisement|commercial|promo|spot|teaser|trailer|film|movie|video|sting|bumper|intro|werbung|werbespot|publicité|publicite|bande-annonce|vidéo|anuncio|comercial|tráiler|película|vídeo|anúncio|propaganda|filme|реклам\\p{L}*|трейлер\\p{L}*|тизер\\p{L}*|ролик\\p{L}*|фильм\\p{L}*|видео";
const FILM_AFTER = new RegExp(
  `^[\\s-]*(?:(?!(?:shots?|clips?)(?!\\p{L}))\\p{L}+\\s+)?(?:${FILM_WORDS})(?!\\p{L})|^[の的장짜리]*\\s*(?:広告|コマーシャル|CM|広告|廣告|广告|광고|予告|预告|預告|예고편|トレーラー|트레일러|ティザー|티저|動画|映像|影片|视频|短片|영상|영화)`,
  "iu",
);
const FILM_BEFORE = new RegExp(`(?<!\\p{L})(?:${FILM_WORDS})\\s+(?:(?:of|von|mit|de|на|в)\\s+)?$`, "iu");
const ENDS_THERE = /^\s*(?:$|[.,;:!?)]|(?:for|about|with|für|über|mit|pour|sur|avec|para|sobre|con|com|для|про|о)(?!\p{L}))/iu;

/** "三十" 30, "十五" 15, "九十" 90, "五" 5; NaN for anything else. */
function hanNumber(text: string): number {
  const [tens, ones] = text.includes("十") ? text.split("十") : ["", text];
  if (text.includes("十") && (tens.length > 1 || ones.length > 1)) return Number.NaN;
  if (!text.includes("十")) return text.length === 1 ? (HAN_DIGITS[text] ?? Number.NaN) : Number.NaN;
  const t = tens === "" ? 1 : HAN_DIGITS[tens];
  const o = ones === "" ? 0 : HAN_DIGITS[ones];
  return t === undefined || o === undefined ? Number.NaN : t * 10 + o;
}

const DE_ONES: Record<string, number> = { ein: 1, eins: 1, zwei: 2, drei: 3, vier: 4, "fünf": 5, sechs: 6, sieben: 7, acht: 8, neun: 9 };
const DE_TEENS: Record<string, number> = {
  zehn: 10, elf: 11, "zwölf": 12, dreizehn: 13, vierzehn: 14, "fünfzehn": 15, sechzehn: 16, siebzehn: 17, achtzehn: 18, neunzehn: 19,
};
const DE_TENS: Record<string, number> = {
  zwanzig: 20, "dreißig": 30, vierzig: 40, "fünfzig": 50, sechzig: 60, siebzig: 70, achtzig: 80, neunzig: 90,
};
const DE_WORD = new RegExp(
  `(?<![\\p{L}])(?:(?:(${Object.keys(DE_ONES).join("|")})und)?(${Object.keys(DE_TENS).join("|")})|(${Object.keys(DE_TEENS).join("|")}))(?![\\p{L}])`,
  "giu",
);
const KO_DIGITS: Record<string, number> = { 일: 1, 이: 2, 삼: 3, 사: 4, 오: 5, 육: 6, 칠: 7, 팔: 8, 구: 9 };
const KO_WORD = /(?<![\p{L}])([일이삼사오육칠팔구]?)(십?)([일이삼사오육칠팔구]?)(?=\s*(초|분))/gu;

/** German number words up to 99 and Korean Sino numerals before a unit, written as digits ("fünfundvierzig" 45). */
function spelledAsDigits(text: string): string {
  const german = text.replace(DE_WORD, (_word, ones: string | undefined, tens: string | undefined, teens: string | undefined) => {
    if (teens) return String(DE_TEENS[teens.toLowerCase()]);
    return String(DE_TENS[(tens as string).toLowerCase()] + (ones ? DE_ONES[ones.toLowerCase()] : 0));
  });
  return german.replace(KO_WORD, (word, tens: string, ten: string, ones: string, unit: string) => {
    // A lone digit is read only as "일 분" (one minute): "이 분" is also "this person".
    if (!ten) return tens === "일" && !ones && unit === "분" ? "1" : word;
    return String((tens ? KO_DIGITS[tens] : 1) * 10 + (ones ? KO_DIGITS[ones] : 0));
  });
}

/**
 * The film length the brief asks for, in seconds, or null when it names none: the largest figure, so a shot's length
 * never wins, and a figure under 15 s only where it is said of the film itself.
 */
export function briefSeconds(brief: string): number | null {
  const text = spelledAsDigits(brief.normalize("NFKC").replace(NOT_LENGTH, " "));
  let best: number | null = null;
  for (const match of text.matchAll(LENGTH)) {
    const word = match[1]?.toLowerCase();
    const amount = word === undefined ? hanNumber(match[4]) : (NUMBER_WORDS[word] ?? Number(word.replace(",", ".")));
    const seconds = Math.round(MINUTE.test(match[2] ?? match[3] ?? match[5]) ? amount * 60 : amount);
    if (!(seconds >= 2) || (best !== null && seconds <= best)) continue;
    const after = text.slice(match.index + match[0].length);
    const ofFilm = FILM_AFTER.test(after) || (FILM_BEFORE.test(text.slice(0, match.index)) && ENDS_THERE.test(after));
    if (seconds >= MIN_FILM_SECONDS || ofFilm) best = seconds;
  }
  return best;
}
