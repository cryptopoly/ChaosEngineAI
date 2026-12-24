/**
 * The film length a brief states ("a 30 s ad", "anderthalb Minuten", "1分30秒の広告"), in the shipping languages (S-N,
 * FE-3). The start card, Overview and the shot suggestion all read it here. `backend_service/storyboard/brief_length.py`
 * has the same rules; both are held to `tests/fixtures/brief_length_cases.json`.
 *
 * The brief is first rewritten so that every length is a figure and a unit (words to digits, "half a minute" to 30 s,
 * "1:30" to 90 s), then the lengths are read, a minute's seconds or half with it. One that is there but not certain
 * ("1.30 min", "1 hour 30 minutes") gives no length at all, never a wrong one.
 */

/** `set_plan` takes a length of 5 to 600 s; another one named in the brief is left for the person to set. */
export const MIN_PLAN_SECONDS = 5;
export const MAX_PLAN_SECONDS = 600;
/** A shorter figure is a shot's length, unless it stands at the film's own word ("a 10 second teaser"). */
const MIN_FILM_SECONDS = 15;

// ---- number words ----
// One to nineteen and the tens, per language (Russian also as "двух минут", "двухминутный" need them).
const ONES = [
  "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
  "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf",
  "un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve",
  "um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito dezenove",
  "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
  "одного двух трёх четырёх пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати",
];
const TENS = [
  "ten twenty thirty forty fifty sixty seventy eighty ninety hundred",
  "dix vingt trente quarante cinquante soixante septante huitante nonante cent",
  "diez veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa cien",
  "dez vinte trinta quarenta cinquenta sessenta setenta oitenta noventa cem",
  "десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто",
  "десяти двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти девяноста ста",
];
const NUMBER_WORDS: Record<string, number> = {
  une: 1, una: 1, uma: 1, duas: 2, "одна": 1, "одну": 1, "одной": 1, "две": 2, "трех": 3, "четырех": 4, veinticinco: 25, catorze: 14,
  "quatre-vingt": 80, "quatre-vingts": 80, "one-hundred": 100, ciento: 100, cento: 100, "полтора": 1.5, "полторы": 1.5, "полутора": 1.5,
};
ONES.forEach((words) => words.split(" ").forEach((word, i) => { NUMBER_WORDS[word] = i + 1; }));
TENS.forEach((words) => words.split(" ").forEach((word, i) => { NUMBER_WORDS[word] = (i + 1) * 10; }));
const ATOM = Object.keys(NUMBER_WORDS).sort((a, b) => b.length - a.length).map((word) => word.replace("-", "[\\s-]")).join("|");
const SPELLED = `(?:${ATOM})(?:[\\s-]+(?:(?:and|et|y|e|и)[\\s-]+)?(?:${ATOM}))*(?!\\p{L})`;

/** "forty-five" 45, "treinta y cinco" 35, "quatre-vingt-dix" 90; NaN for "two hundred"; of "one and two" the last. */
function spelledNumber(text: string): number {
  const parts = Array.from(text.toLowerCase().matchAll(new RegExp(`(?<!\\p{L})(?:${ATOM})(?!\\p{L})`, "gu")), (m) => NUMBER_WORDS[m[0].replace(/\s/g, "-")]);
  let total = 0;
  let room = Infinity;
  for (const part of parts) {
    if (part >= room) return parts.includes(100) ? Number.NaN : parts[parts.length - 1];
    total += part;
    room = part === 100 ? 100 : part === 60 || part === 80 ? 20 : part >= 20 && part % 10 === 0 ? 10 : 0;
  }
  return total;
}

// Han numerals before a CJK unit ("三十秒", "一分钟", "一百二十秒"); "十分" alone is "very".
const HAN_DIGITS: Record<string, number> = { 一: 1, 二: 2, 两: 2, 兩: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9 };
const HAN_NUMBER = "(?<![一二两兩三四五六七八九十百千零])(?!十分(?![钟鐘間]))[一二两兩三四五六七八九十百零]{1,6}";

/** "三十" 30, "十五" 15, "百二十" 120, "五" 5; NaN for anything else. */
function hanNumber(text: string): number {
  const m = /^(?:([一二两兩三四五六七八九]?)(百)零?)?(?:([一二两兩三四五六七八九]?)(十))?([一二两兩三四五六七八九]?)$/.exec(text);
  if (!m) return Number.NaN;
  return (m[2] ? (HAN_DIGITS[m[1]] ?? 1) * 100 : 0) + (m[4] ? (HAN_DIGITS[m[3]] ?? 1) * 10 : 0) + (HAN_DIGITS[m[5]] ?? 0);
}

const DE_ONES: Record<string, number> = {
  ein: 1, eins: 1, eine: 1, einer: 1, einem: 1, zwei: 2, drei: 3, vier: 4, "fünf": 5, sechs: 6, sieben: 7, acht: 8, neun: 9,
};
const DE_TEENS: Record<string, number> = {
  zehn: 10, elf: 11, "zwölf": 12, dreizehn: 13, vierzehn: 14, "fünfzehn": 15, sechzehn: 16, siebzehn: 17, achtzehn: 18, neunzehn: 19,
};
const DE_TENS: Record<string, number> = {
  zwanzig: 20, "dreißig": 30, vierzig: 40, "fünfzig": 50, sechzig: 60, siebzig: 70, achtzig: 80, neunzig: 90,
};
const DE_UNIT = "(?=[\\s-]*(?:minuten?|min|minütig\\p{L}*|sekunden?|sek|sekündig\\p{L}*|stunden?)(?!\\p{L}))";
const DE_ONE = Object.keys(DE_ONES).sort((a, b) => b.length - a.length).join("|");
// "fünfundvierzig", "hundertzwanzig"; and only at a unit "drei", "zweieinhalb", "anderthalb" (also "zweiminütig").
const DE_WORD = new RegExp(
  `(?<!\\p{L})(?:((?:ein)?hundert(?:und)?)?(?:(?:(${DE_ONE})und)?(${Object.keys(DE_TENS).join("|")})|(${Object.keys(DE_TEENS).join("|")}))(?:(?!\\p{L})|${DE_UNIT})`
  + `|(?:(anderthalb)|(?:ein)?(hundert)|(${DE_ONE})(einhalb)?)${DE_UNIT})`,
  "giu",
);

const KO_DIGITS: Record<string, number> = { 일: 1, 이: 2, 삼: 3, 사: 4, 오: 5, 육: 6, 칠: 7, 팔: 8, 구: 9 };
const KO_DIGIT = "[일이삼사오육칠팔구]";
// A lone digit is a length only as "일 분" or where a length goes on ("이 분 삼십 초", "삼 분짜리"): "이 분" is also "this person".
const KO_WORD = new RegExp(
  `(?<!\\p{L})(?:(백)?(${KO_DIGIT}?)(십)(${KO_DIGIT}?)(?=\\s*[초분])|(백)(${KO_DIGIT}?)(?=\\s*[초분])|(일)(?=\\s*분)`
  + `|(${KO_DIGIT})(?=\\s*분\\s*(?:짜리|반(?!\\p{L})|(?:\\d+|[일이삼사오육칠팔구십]+)\\s*초)))`,
  "gu",
);

// ---- rewriting ----
// Where a figure can start: not after a Latin or Cyrillic letter ("mp4s") or inside a number ("1,40", ".5"). A comma, a
// colon or a full stop that ends words is no part of one: "一只狐狸，40秒" and "广告：15秒" have "," and ":" after NFKC.
const START = "(?<![\\p{Script=Latin}\\p{Script=Cyrillic}\\p{N}])(?<!\\d[.,:])(?<!(?!\\.)\\P{L}\\.)(?<!^\\.)";
// Not lengths: a decade ("in the 1980s", "the '70s", "the 80s and 90s", "a 90s-style advert", "los 80s"), an age ("in
// her 30s", "the over 60s", but not "our 30s ad") and a time of day ("8点30分", "7時10分", "8시 5분").
const NOT_LENGTH =
  /\b\d{4}s\b|(?:\bover-|\b(?:the[\s-]+over|the|early|mid|late|los|os|años|anos|estilo)[\s-]+|['’]|\b(?:his|her|their|my|your|our|its|sus|seus)[\s-]+(?!\d0s[\s-]+(?:ads?|adverts?|films?|movie|videos?|trailer|teaser|spots?|clips?|commercial|promo)\b))\d0s(?:(?:\s*[,/–-]\s*|\s+(?:and|or|to|y|e)\s+)\d0s)*\b|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia|stil)\b|\d{1,2}\s*[点點時时시]\s*\d{1,2}\s*[分분]/gi;
const HALF_MINUTE = new RegExp(
  "(?<!\\p{L})(?<!and a )(?<!and-a-)(?<!und eine )"
  + "(?:half[\\s-]+a[\\s-]+minute|half[\\s-]+minute|halbe[nr]?\\s+minute|halbminütig\\p{L}*|demie?[\\s-]minute|(?<!\\by )medio\\s+minuto|(?<!\\be )meio\\s+minuto|пол[\\s-]?минуты|полуминутн\\p{L}*)(?!\\p{L})",
  "giu",
);
const RU_ADJECTIVE = new RegExp(`(?<!\\p{L})(${ATOM}|одно)(?=(?:минутн|секундн))`, "giu");

// A full-width comma, or a colon, after a title or a shape that ends in a figure ("速度与激情7，30秒", "EP3：40秒", "16:9，30秒")
// gets a space, so it is no part of a number. Not where it may be one: "1，40分", "1．5分", a clock ("1：30", "7:10分",
// "片长1:30分钟") and "1:40秒".
const WIDE_COMMA = /，(?!\d\d\s*(?:[分분]|min))|(?<=\d\d|[:：]\d)，|(?<=\p{L}\s?\d)，(?=10)|(?<!\d)．|(?<=\d{4})．|．(?=\d\d\s*[秒초s])/gu;
const TITLE_END = "(?<=(?:[^\\P{L}长長度约約]\\s?|[:：])\\d{1,2})";
const TITLE_COLON = new RegExp(
  "(?<=\\d)[:：](?=\\d(?![\\d:：]))|(?<=\\d{4})[:：](?=\\d)|(?<=\\d)：(?=\\d+\\s*[秒초s])"
  + `|${TITLE_END}(?:[:：](?=\\d+\\s*(?:[秒초]|分[钟鐘間]))|：(?=\\d+\\s*[分분]))`
  + "|(?<=[^\\P{L}长長度约約]\\d{1,2})[:：](?=\\d+\\s*[ms]|\\d[:：])",
  "gu",
);

/** The brief with its number words before a unit as digits, and halves of a minute in seconds. */
function inFigures(brief: string): string {
  return brief
    .replace(/(\d)\s*½/g, "$1.5").replace(/½/g, "0.5")
    .replace(/[^，．：]+/g, (part) => part.normalize("NFKC"))
    .replace(WIDE_COMMA, "$& ").replace(TITLE_COLON, "$& ").normalize("NFKC")
    .replace(/(\d)\s+1\/2(?![\d/])/g, "$1.5").replace(/(?<![\d/.,])1\/2(?![\d/])/g, "0.5")
    .replace(NOT_LENGTH, " ")
    .replace(/(?<![\p{L}\p{N}.,])(\d{1,2})\s*m\s*(\d{1,2})\s*s(?!\p{L})/giu, "$1 min $2 s")
    .replace(DE_WORD, (_word, hundreds: string, ones: string, tens: string, teens: string, oneAndHalf: string, hundred: string, digit: string, half: string) => {
      if (oneAndHalf) return "1.5";
      if (hundred) return "100";
      if (digit) return String(DE_ONES[digit.toLowerCase()] + (half ? 0.5 : 0));
      const rest = teens ? DE_TEENS[teens.toLowerCase()] : DE_TENS[tens.toLowerCase()] + (ones ? DE_ONES[ones.toLowerCase()] : 0);
      return String((hundreds ? 100 : 0) + rest);
    })
    .replace(KO_WORD, (_word, hundred: string, tens: string, ten: string, ones: string, only: string, onlyOnes: string, one: string, digit: string) => {
      if (ten) return String((hundred ? 100 : 0) + (KO_DIGITS[tens] ?? 1) * 10 + (KO_DIGITS[ones] ?? 0));
      if (only) return String(100 + (KO_DIGITS[onlyOnes] ?? 0));
      return String(KO_DIGITS[one ?? digit]);
    })
    .replace(HALF_MINUTE, "30 s").replace(/半分[钟鐘]/g, "30秒")
    .replace(RU_ADJECTIVE, (word) => `${NUMBER_WORDS[word.toLowerCase()] ?? 1}-`);
}

// ---- the film's own words ----
// Next to a short figure or a "1:30": "a 10 second teaser", "un anuncio de 10 segundos", "10秒の広告".
const FILM_WORDS =
  "ads?|adverts?|advertisement|commercial|promo|spot|teaser|trailer|film|movie|video|sting|bumper|intro|werbung|werbespot|publicité|publicite|bande-annonce|vidéo|anuncio|comercial|tráiler|película|vídeo|anúncio|propaganda|filme|реклам\\p{L}*|трейлер\\p{L}*|тизер\\p{L}*|ролик\\p{L}*|фильм\\p{L}*|видео";
const CJK_FILM_WORDS = "広告|コマーシャル|CM|廣告|广告|광고|予告|预告|預告|예고편|トレーラー|트레일러|ティザー|티저|動画|映像|影片|视频|短片|영상|영화";
const FILM_AFTER = new RegExp(
  `^[\\s-]*(?:(?!(?:shots?|clips?)(?!\\p{L}))\\p{L}+\\s+)?(?:${FILM_WORDS})(?!\\p{L})|^[の的장짜리]*\\s*(?:${CJK_FILM_WORDS})`,
  "iu",
);
const FILM_BEFORE = new RegExp(`(?<!\\p{L})(?:${FILM_WORDS})\\s+(?:(?:of|von|mit|de|на|в)\\s+)?$`, "iu");
const ENDS_THERE = /^\s*(?:$|[.,;:!?)]|(?:for|about|with|für|über|mit|pour|sur|avec|para|sobre|con|com|для|про|о)(?!\p{L}))/iu;
// The length of each shot, however long: "20 second clips", "four shots of 20 seconds", "30 seconds each".
const SHOT_WORDS = "shots|clips|scenes|takes|einstellungen|szenen|plans|planos|tomas|escenas|cenas|шот\\p{L}*|кадр\\p{L}*|план\\p{L}*|сцен\\p{L}*";
const SHOTS_AFTER = new RegExp(`^[\\s-]*(?:${SHOT_WORDS}|each|per|jeweils|chacun\\p{L}*|cada)(?!\\p{L})|^\\s*(?:ずつ|の(?:カット|ショット)|的(?:镜头|鏡頭)|씩|(?:짜리\\s*)?(?:컷|샷))`, "iu");
const SHOTS_BEFORE = new RegExp(`(?<!\\p{L})(?:${SHOT_WORDS})\\s+(?:of|von|à|de|по)\\s+$`, "iu");

// ---- "1:30" ----
const CLOCK = new RegExp(
  `${START}(\\d{1,2})(?:\\s*:|\\s*['’′]\\s*(?=[0-5]\\d))([0-5]\\d)(?:\\s*(?:''|’’|′′|["”]))?(?![\\p{L}\\p{N}:])`
  + "(\\s*(?:minutes?|mins?|minuten?|minutos?|минут\\p{L}*|мин)(?!\\p{L}))?",
  "giu",
);
const NO_CLOCK = /^\s*(?:s(?:ec(?:ond)?s?)?(?!\p{L})|[ap]\.?\s?m\b|uhr|o'clock|h\b|in the (?:morning|afternoon|evening)|에(?!\p{L}))/iu;
const LENGTH_CUE = new RegExp(
  "(?:(?<!\\p{L})(?:runs?|lasts?|running(?: time)?|runtime|length|duration|dauert|länge|laufzeit|dure|durée|dura|duración|duração|длительность|длина|длится|продолжительность)[\\s:=]+(?:(?:of|for|is|de|von)\\s+)?"
  + `|(?:長さ|尺|时长|時長|长度|長度|길이|분량)[はが是는은:\\s]*|(?<!\\p{L})(?:${FILM_WORDS})[\\s,:(–-]+(?:(?:of|von|mit|de|на|в)\\s+)?|(?:${CJK_FILM_WORDS})[\\s,、:(]*)$`,
  "iu",
);

/** "1:30" (also 1'30") where it is said of the film is written in seconds; elsewhere it is a time of day or a shape. */
function clocksInSeconds(text: string): string {
  return text.replace(CLOCK, (clock, minutes: string, seconds: string, unit: string | undefined, at: number) => {
    const before = text.slice(0, at);
    const after = text.slice(at + clock.length);
    const shape = /^(?:9|10)$/.test(minutes) && Number(seconds) >= 16 && Number(seconds) <= 21;
    const alone = /(?:^|[,;:(–—-]|\n)\s*$/.test(before) && /^\s*[.)]?\s*$/.test(after);
    const said = unit !== undefined || alone || /^[\s-]*(?:long|lang)(?!\p{L})/iu.test(after) || FILM_AFTER.test(after)
      || (LENGTH_CUE.test(before) && (ENDS_THERE.test(after) || /^\s*[、。はで]/.test(after)));
    return said && !shape && !NO_CLOCK.test(after) ? `${Number(minutes) * 60 + Number(seconds)} s` : " ";
  });
}

// ---- a figure and its unit ----
const SECOND_UNITS = "seconds?|secs?|s|sekunden?|sek|sekündig\\p{L}*|secondes?|segundos?|seg|секунд\\p{L}*|сек";
const MINUTE_UNITS = "minutes?|mins?|minuten?|minütig\\p{L}*|minutos?|минут\\p{L}*|мин";
const HOUR_UNITS = "hours?|hrs?|h|stunden?|heures?|horas?|час\\p{L}*";
// "三分之一", "三分の一" and "3분의 1" are a third, "一分一秒" is every moment, "1分間に30回" a rate.
const CJK_UNITS = "秒|分钟|分鐘|分間(?!に\\s*\\d)|分(?!之|間に\\s*\\d|の[一二三四五六七八九\\d]|一秒)|초|분(?!의\\s*[\\d일이삼사오])|小时|小時|時間|시간";
// Digits may follow a CJK letter ("一个1分钟"); number words stand alone.
const NUMBER = `${START}\\d+(?:[.,]\\d+)?|(?<![\\p{L}\\p{N}])${SPELLED}`;
const HALF = "[\\s-]+(?:and[\\s-]+a[\\s-]+(?:half|quarter)|et[\\s-]+(?:demie?|(?:un[\\s-]+)?quart)|y[\\s-]+(?:medi[oa]|(?:un[\\s-]+)?cuarto)|e[\\s-]+(?:mei[oa]|(?:um[\\s-]+)?quarto)|с[\\s-]+половиной)(?!\\p{L})";
const QUARTER = /quart|cuarto/i;
const CJK_HALF = "半[钟鐘]?|\\s*반(?=\\P{L}|$|짜리|의|동안|정도|길이|분량)";
const LENGTH = new RegExp(
  `(${NUMBER})(${HALF})?(?:[\\s-]*(${SECOND_UNITS}|${MINUTE_UNITS}|${HOUR_UNITS})(?!\\p{L})(${HALF})?|\\s*(${CJK_UNITS})(${CJK_HALF})?)`
  + `|(${HAN_NUMBER})\\s*(${CJK_UNITS})(${CJK_HALF})?|(?<!\\p{L})(minute|minuto|минут[ау])(${HALF})`,
  "giu",
);
const MINUTE = new RegExp(`^(?:${MINUTE_UNITS}|分钟|分鐘|分間|分|분)$`, "iu");
const HOUR = new RegExp(`^(?:${HOUR_UNITS}|小时|小時|時間|시간)$`, "iu");
// What goes on after the minutes: "30 seconds", "and 30 s", "30秒", or the bare "30" of "1 min 30".
const AND = "(?:(?:and|und|et|y|e|и)[\\s-]+|[と零又]\\s*)?";
const PART = `(\\d{1,2}(?:[.,]\\d+)?|${SPELLED}|[一二三四五六七八九十]{1,3})`;
const SECONDS_NEXT = new RegExp(`^[\\s,-]*${AND}${PART}[\\s-]*(?:(?:${SECOND_UNITS})(?!\\p{L})|[秒초])`, "iu");
const MINUTES_NEXT = new RegExp(`^[\\s,-]*${AND}${PART}[\\s-]*(?:(?:${MINUTE_UNITS})(?!\\p{L})|[分분])`, "iu");
const BARE_NEXT = new RegExp(`^[\\s-]*${AND}([0-5]\\d|${SPELLED})(?!(?![の的])[\\p{L}\\p{N}%°]|[.,:x×/]\\s*\\d)`, "iu");
const POINT_BEFORE = /(?<!\p{L})(?:point|comma|komma|virgule|coma|vírgula|целых)\s+$/iu;

function amountOf(text: string): number {
  if (/^\d/.test(text)) return Number(text.replace(",", "."));
  return /^[一二两兩三四五六七八九十百零]/.test(text) ? hanNumber(text) : spelledNumber(text);
}

/**
 * The film length the brief asks for, in seconds, or null when it names none or none for certain: the largest one, so
 * a shot's length never wins, and one under 15 s only where it is said of the film itself.
 */
export function briefSeconds(brief: string): number | null {
  const text = clocksInSeconds(inFigures(brief));
  let best: number | null = null;
  LENGTH.lastIndex = 0;
  for (let m = LENGTH.exec(text); m; m = LENGTH.exec(text)) {
    const unit = m[3] ?? m[5] ?? m[8] ?? m[10];
    const minutes = MINUTE.test(unit);
    const half = m[2] ?? m[4] ?? m[6] ?? m[9] ?? m[11];
    const figure = m[1] ?? m[7];
    const before = text.slice(0, m.index);
    let end = m.index + m[0].length;
    if (HOUR.test(unit)) {
      if (MINUTES_NEXT.test(text.slice(end))) return null; // a film of hours is not made here
      continue;
    }
    const amount = figure === undefined ? 1 : amountOf(figure);
    // "two hundred seconds", "one point five minutes", "1.30 min", which is 1:30 to some and 1.3 to others, and "7,30秒",
    // where the comma may end a title.
    const unsure = (minutes ? /[.,](?!25|50|75)\d\d$/ : /,\d\d$/).test(figure ?? "") || (m[5] && figure?.includes(","));
    if (Number.isNaN(amount) || POINT_BEFORE.test(before) || unsure) return null;
    let seconds = (amount + (!half ? 0 : QUARTER.test(half) ? 0.25 : 0.5)) * (minutes ? 60 : 1);
    let more = false;
    if (minutes && !half) {
      const rest = text.slice(end).replace(/^\./, (dot) => (/^(?:min|мин)$/i.test(unit) ? " " : dot));
      const named = SECONDS_NEXT.exec(rest);
      const bare = named ? null : BARE_NEXT.exec(rest);
      const next = named ?? bare;
      const tail = next ? rest.slice(next[0].length) : "";
      const said = named ? !SHOTS_AFTER.test(tail) : ENDS_THERE.test(tail) || /^\s*(?:de|of)\s|^[の的]/.test(tail) || FILM_AFTER.test(tail);
      const part = next ? amountOf(next[1]) : Number.NaN;
      if (next && said && part < 60) {
        seconds += part;
        end += next[0].length;
        LENGTH.lastIndex = end;
        more = true;
      }
    }
    seconds = Math.round(seconds);
    const after = text.slice(end);
    if (SHOTS_AFTER.test(after) || SHOTS_BEFORE.test(before)) continue;
    // "七分" is also seven tenths: with a Han numeral a bare 分 is a minute only where the film is named.
    if (m[7] && unit === "分" && !half && !more && !/^[の的間]/.test(after) && !FILM_AFTER.test(after)) continue;
    if (!(seconds >= 2) || (best !== null && seconds <= best)) continue;
    const ofFilm = FILM_AFTER.test(after) || (FILM_BEFORE.test(before) && ENDS_THERE.test(after));
    if (seconds >= MIN_FILM_SECONDS || ofFilm) best = seconds;
  }
  return best;
}
