// Text normalization and sentence splitting for Soprano-1.1-80M.
// Faithful JS port of ekwek1/soprano's text_normalizer.py, text_splitter.py, and _preprocess_text,
// plus iOS smart punctuation and "ok"/"OK" -> "okay" handling.

const ONES = ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const SCALES = ['', 'thousand', 'million', 'billion', 'trillion'];

const ORDINAL_MAP = {
  one: 'first', two: 'second', three: 'third', five: 'fifth', eight: 'eighth', nine: 'ninth', twelve: 'twelfth',
};

function underThousand(n) {
  const parts = [];
  const h = Math.floor(n / 100);
  const rem = n % 100;
  if (h) parts.push(ONES[h] + ' hundred');
  if (rem >= 20) {
    const t = Math.floor(rem / 10);
    const o = rem % 10;
    parts.push(o ? `${TENS[t]} ${ONES[o]}` : TENS[t]);
  } else if (rem > 0) {
    parts.push(ONES[rem]);
  }
  return parts.join(' ');
}

export function numberToWords(num) {
  if (!Number.isFinite(num) || num < 0) return String(num);
  if (num === 0) return 'zero';
  if (num >= 1e15) return [...String(num)].map((d) => (d === '0' ? 'zero' : ONES[+d])).join(' ');
  const parts = [];
  let scale = 0;
  let n = Math.floor(num);
  while (n > 0) {
    const chunk = n % 1000;
    if (chunk) {
      const words = underThousand(chunk);
      parts.unshift(SCALES[scale] ? `${words} ${SCALES[scale]}` : words);
    }
    n = Math.floor(n / 1000);
    scale++;
  }
  return parts.join(' ');
}

function ordinalToWords(numStr) {
  const words = numberToWords(Number(numStr));
  const parts = words.split(' ');
  const last = parts.pop();
  let ord;
  if (ORDINAL_MAP[last]) ord = ORDINAL_MAP[last];
  else if (last.endsWith('y')) ord = last.slice(0, -1) + 'ieth';
  else ord = last + 'th';
  parts.push(ord);
  return parts.join(' ');
}

function expandYearOrNumber(numStr) {
  if (numStr.length > 15) return [...numStr].map((d) => (d === '0' ? 'zero' : ONES[+d])).join(' ');
  const num = Number(numStr);
  if (num > 1000 && num < 3000) {
    if (num === 2000) return 'two thousand';
    if (num > 2000 && num < 2010) return 'two thousand ' + numberToWords(num % 100);
    if (num % 100 === 0) return numberToWords(Math.floor(num / 100)) + ' hundred';
    const hi = Math.floor(num / 100);
    const lo = num % 100;
    const loStr = lo < 10 ? 'oh ' + ONES[lo] : numberToWords(lo);
    return `${numberToWords(hi)} ${loStr}`;
  }
  return numberToWords(num);
}

const ABBREVIATIONS = [
  ['mrs', 'misess'], ['ms', 'miss'], ['mr', 'mister'], ['dr', 'doctor'],
  ['st', 'saint'], ['co', 'company'], ['jr', 'junior'], ['maj', 'major'],
  ['gen', 'general'], ['drs', 'doctors'], ['rev', 'reverend'], ['lt', 'lieutenant'],
  ['hon', 'honorable'], ['sgt', 'sergeant'], ['capt', 'captain'], ['esq', 'esquire'],
  ['ltd', 'limited'], ['col', 'colonel'], ['ft', 'fort'],
].map(([k, v]) => [new RegExp(`\\b${k}\\.`, 'gi'), v]);

const CASED_ABBREVIATIONS = [
  ['Hz', 'hertz'], ['kHz', 'kilohertz'],
  ['KBs', 'kilobytes'], ['KB', 'kilobyte'],
  ['MBs', 'megabytes'], ['MB', 'megabyte'],
  ['GBs', 'gigabytes'], ['GB', 'gigabyte'],
  ['TBs', 'terabytes'], ['TB', 'terabyte'],
  ['APIs', "a p i's"], ['API', 'a p i'],
  ['CLIs', "c l i's"], ['CLI', 'c l i'],
  ['CPUs', "c p u's"], ['CPU', 'c p u'],
  ['GPUs', "g p u's"], ['GPU', 'g p u'],
  ['Ave', 'avenue'], ['etc', 'et cetera'],
  ['Mon', 'monday'], ['Tues', 'tuesday'], ['Wed', 'wednesday'],
  ['Thurs', 'thursday'], ['Fri', 'friday'], ['Sat', 'saturday'],
  ['Jan', 'january'], ['Feb', 'february'], ['Mar', 'march'], ['Apr', 'april'],
  ['Aug', 'august'], ['Sept', 'september'], ['Oct', 'october'], ['Nov', 'november'], ['Dec', 'december'],
  ['and/or', 'and or'],
].map(([k, v]) => [new RegExp(`\\b${k.replace('/', '\\/')}\\b`, 'g'), v]);

const SPECIAL_CHARS = [
  [/@/g, ' at '],
  [/&/g, ' and '],
  [/%/g, ' percent '],
  [/:/g, '.'],
  [/;/g, ','],
  [/\+/g, ' plus '],
  [/\\/g, ' backslash '],
  [/~/g, ' about '],
  [/(^| )<3/g, ' heart '],
  [/<=/g, ' less than or equal to '],
  [/>=/g, ' greater than or equal to '],
  [/</g, ' less than '],
  [/>/g, ' greater than '],
  [/=/g, ' equals '],
  [/\//g, ' slash '],
  [/_/g, ' '],
  [/\*/g, ' '],
];

function normalizeUnicode(text) {
  return text
    .replace(/[\u2014\u2013]/g, ' - ')
    .replace(/[\u2018\u2019\u02bc]/g, "'")
    .replace(/[\u201c\u201d\u00ab\u00bb]/g, '"')
    .replace(/\u2026/g, '...')
    .replace(/[\u00a0\u2000-\u200b\u202f]/g, ' ')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

function normalizeNewlines(text) {
  return text
    .split('\n')
    .map((line) => {
      line = line.trim();
      if (!line) return '';
      return /[.!?]$/.test(line) ? line : `${line}.`;
    })
    .filter(Boolean)
    .join(' ');
}

function normalizeNumbers(text) {
  text = text.replace(/#(\d)/g, 'number $1');
  text = text.replace(/\b(\d+)([KMBT])\b/gi, (_, num, suf) => {
    const map = { K: 'thousand', M: 'million', B: 'billion', T: 'trillion' };
    return `${num} ${map[suf.toUpperCase()]}`;
  });
  text = text.replace(/(\d[\d,]+\d)/g, (m) => m.replace(/,/g, ''));
  text = text.replace(/(^|[^/])(\d\d?[/-]\d\d?[/-]\d\d(?:\d\d)?)($|[^/])/g, (_, pre, d, post) => {
    return pre + d.split(/[./-]/).join(' dash ') + post;
  });
  text = text.replace(/(\(?\d{3}\)?[-.\s]\d{3}[-.\s]?\d{4})/g, (m) => {
    const d = m.replace(/\D/g, '');
    if (d.length !== 10) return m;
    return `${[...d.slice(0, 3)].join(' ')}, ${[...d.slice(3, 6)].join(' ')}, ${[...d.slice(6)].join(' ')}`;
  });
  text = text.replace(/(\d\d?:\d\d(?::\d\d)?)/g, (m) => {
    const parts = m.split(':');
    if (parts.length === 2) {
      const [h, min] = parts;
      if (min === '00') {
        if (+h === 0) return '0';
        if (+h > 12) return `${h} minutes`;
        return `${h} o'clock`;
      }
      return `${h} ${min.startsWith('0') ? 'oh ' + min.slice(1) : min}`;
    }
    const [h, min, sec] = parts;
    const fmt = (x, zero) => (x === '00' ? zero : x.startsWith('0') ? 'oh ' + x.slice(1) : x);
    if (+h !== 0) return `${h} ${fmt(min, 'oh oh')} ${fmt(sec, '')}`.trim();
    if (min !== '00') return `${min} ${fmt(sec, 'oh oh')}`.trim();
    return sec;
  });
  text = text.replace(/£([\d,]*\d+)/g, '$1 pounds');
  text = text.replace(/\$([\d.,]*\d+)/g, (_, m) => {
    const parts = m.split('.');
    if (parts.length > 2) return `${m} dollars`;
    const dollars = parts[0] ? Number(parts[0].replace(/,/g, '')) : 0;
    const cents = parts[1] ? Number(parts[1]) : 0;
    if (dollars && cents) {
      return `${dollars} ${dollars === 1 ? 'dollar' : 'dollars'}, ${cents} ${cents === 1 ? 'cent' : 'cents'}`;
    }
    if (dollars) return `${dollars} ${dollars === 1 ? 'dollar' : 'dollars'}`;
    if (cents) return `${cents} ${cents === 1 ? 'cent' : 'cents'}`;
    return 'zero dollars';
  });
  text = text.replace(/(\d+(?:\.\d+)+)/g, (m) => {
    const parts = m.split('.');
    return parts[0] + ' point ' + parts.slice(1).map((p) => [...p].join(' ')).join(' point ');
  });
  text = text.replace(/(\d\s?\*\s?\d)/g, (m) => m.split('*').join(' times '));
  text = text.replace(/(\d\s?\/\s?\d)/g, (m) => m.split('/').join(' over '));
  text = text.replace(/(\d\s?\+\s?\d)/g, (m) => m.split('+').join(' plus '));
  text = text.replace(/(\d?\s?-\s?\d)/g, (m) => m.split('-').join(' minus '));
  text = text.replace(/(\d+(?:\/\d+)+)/g, (m) => {
    const parts = m.split('/');
    return parts.join(parts.length === 2 ? ' over ' : ' slash ');
  });
  text = text.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_, num) => ordinalToWords(num));
  for (let i = 0; i < 2; i++) {
    text = text.replace(/(\d[a-z]|[a-z]\d)/gi, (m) => `${m[0]} ${m[1]}`);
  }
  text = text.replace(/\d+/g, (m) => expandYearOrNumber(m));
  return text;
}

function normalizeSpecial(text) {
  text = text.replace(/https?:\/\//g, 'h t t p s colon slash slash ');
  text = text.replace(/(.) - (.)/g, '$1, $2');
  text = text.replace(/([A-Za-z])\.([A-Za-z])/g, '$1 dot $2');
  text = text.replace(/([(\[{][^)\]}]*[)\]}])(.|$)/g, (m) => {
    let s = m.replace(/[(\[{]/g, ', ');
    s = s.replace(/[)\]}][^$.!?,]/g, ', ');
    s = s.replace(/[)\]}]/g, '');
    return s;
  });
  return text;
}

function expandAbbreviations(text) {
  for (const [re, rep] of ABBREVIATIONS) text = text.replace(re, rep);
  for (const [re, rep] of CASED_ABBREVIATIONS) text = text.replace(re, rep);
  return text;
}

function normalizeMixedCase(text) {
  return text.replace(/\b([A-Z][a-z]*)+\b/g, (match) => {
    const parts = match.match(/[A-Z][a-z]*/g);
    if (!parts || parts.length === 1 || parts.length === match.length) return match;
    if (parts.length === match.length - 1 && match.endsWith('s')) return `${match.slice(0, -1)}'s`;
    return parts.join(' ');
  });
}

export function cleanText(text) {
  text = normalizeUnicode(String(text));
  text = text.replace(/\b(?:o\.k\.(?![a-z0-9])|ok\b)/gi, 'okay');
  text = normalizeNewlines(text);
  text = normalizeNumbers(text);
  text = normalizeSpecial(text);
  text = expandAbbreviations(text);
  text = normalizeMixedCase(text);
  for (const [re, rep] of SPECIAL_CHARS) text = text.replace(re, rep);
  text = text.toLowerCase();
  text = text.replace(/[^a-z !$%&'*+,-./0-9<>?_]/g, '');
  text = text.replace(/[<>/_+]/g, '');
  text = text.replace(/\s+/g, ' ').replace(/ ([.?!,])/g, '$1').trim();
  text = text
    .replace(/\.{3,}/g, '[ELLIPSIS]')
    .replace(/,+/g, ',')
    .replace(/[.,]*\.[.,]*/g, '.')
    .replace(/[.,!]*![.,!]*/g, '!')
    .replace(/[.,!?]*\?[.,!?]*/g, '?')
    .replace(/\[ELLIPSIS\]/g, '...');
  text = text.replace(/(\w)\1{2,}/g, (m) => m.slice(0, 2));
  return text;
}

export function splitAndRecombine(text, desiredLength = 1, maxLength = 300) {
  text = text.replace(/\n\n+/g, '\n').replace(/\s+/g, ' ').replace(/[“”]/g, '"');
  const rv = [];
  let inQuote = false;
  let current = '';
  let splitPos = [];
  let pos = -1;
  const endPos = text.length - 1;

  const seek = (delta) => {
    const neg = delta < 0;
    for (let i = 0; i < Math.abs(delta); i++) {
      if (neg) {
        pos--;
        current = current.slice(0, -1);
      } else {
        pos++;
        current += text[pos];
      }
      if (text[pos] === '"') inQuote = !inQuote;
    }
    return text[pos];
  };
  const peek = (delta) => {
    const p = pos + delta;
    return p < endPos && p >= 0 ? text[p] : '';
  };
  const commit = () => {
    rv.push(current);
    current = '';
    splitPos = [];
  };

  while (pos < endPos) {
    let c = seek(1);
    if (current.length >= maxLength) {
      if (splitPos.length > 0 && current.length > desiredLength / 2) {
        seek(-(pos - splitPos.at(-1)));
      } else {
        while (!'!?.\n '.includes(c) && pos > 0 && current.length > desiredLength) c = seek(-1);
      }
      commit();
    } else if (!inQuote && ('!?\n'.includes(c) || (c === '.' && '\n '.includes(peek(1))))) {
      while (pos < text.length - 1 && current.length < maxLength && '!?.'.includes(peek(1))) c = seek(1);
      splitPos.push(pos);
      if (current.length >= desiredLength) commit();
    } else if (inQuote && peek(1) === '"' && '\n '.includes(peek(2))) {
      seek(2);
      splitPos.push(pos);
    }
  }
  rv.push(current);
  return rv.map((s) => s.trim()).filter((s) => s.length > 0 && !/^[\s.,;:!?]*$/.test(s));
}

export function prepareSentences(text, minLength = 30) {
  const cleaned = cleanText(String(text).trim());
  if (!cleaned) return [];
  let sentences = splitAndRecombine(cleaned);
  if (minLength > 0 && sentences.length > 1) {
    const merged = [];
    for (let i = 0; i < sentences.length; i++) {
      const cur = sentences[i];
      if (cur.length < minLength) {
        if (merged.length) merged[merged.length - 1] = `${merged.at(-1)} ${cur}`.trim();
        else if (i + 1 < sentences.length) sentences[i + 1] = `${cur} ${sentences[i + 1]}`.trim();
        else merged.push(cur);
      } else {
        merged.push(cur);
      }
    }
    sentences = merged;
  }
  return sentences;
}
