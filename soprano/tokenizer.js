// Minimal BPE tokenizer matching Soprano-1.1-80M's HuggingFace tokenizer.json:
// Normalizer: Lowercase -> Replace(\s+ -> " ")
// PreTokenizer: Digits(individual_digits=true) -> Split(\s+|\w+|[^\w\s]+, Isolated)
// Model: BPE with merges (no byte fallback, [UNK]=0, [TEXT]=1, [START]=2, [STOP]=3).

export const UNK_ID = 0;
export const TEXT_ID = 1;
export const START_ID = 2;
export const STOP_ID = 3;

export function createTokenizer(tokenizerJson) {
  const rawVocab = tokenizerJson.model?.vocab;
  const rawMerges = tokenizerJson.model?.merges;
  if (!rawVocab || !rawMerges) throw new Error('Invalid Soprano tokenizer.json');

  // Keep only text tokens (skip the 8000 audio token entries to stay tiny in memory).
  const vocab = new Map();
  for (const [token, id] of Object.entries(rawVocab)) {
    if (id >= 8004 || id <= 3) vocab.set(token, id);
  }

  const merges = new Map();
  for (let i = 0; i < rawMerges.length; i++) {
    const pair = rawMerges[i];
    const key = Array.isArray(pair) ? `${pair[0]}\0${pair[1]}` : pair.replace(' ', '\0');
    merges.set(key, i);
  }

  const unkId = vocab.get(tokenizerJson.model.unk_token ?? '[UNK]') ?? UNK_ID;
  const textId = vocab.get('[TEXT]') ?? TEXT_ID;
  const startId = vocab.get('[START]') ?? START_ID;
  const stopId = vocab.get('[STOP]') ?? STOP_ID;

  function encodePiece(piece) {
    const syms = [...piece];
    while (syms.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const rank = merges.get(`${syms[i]}\0${syms[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      syms.splice(bestIdx, 2, syms[bestIdx] + syms[bestIdx + 1]);
    }
    return syms.map((s) => vocab.get(s) ?? unkId);
  }

  function encodeText(text) {
    const norm = text.toLowerCase().replace(/\s+/g, ' ');
    const ids = [];
    for (const match of norm.matchAll(/\s+|\w+|[^\w\s]+/g)) {
      for (const part of match[0].matchAll(/\d|[^\d]+/g)) {
        ids.push(...encodePiece(part[0]));
      }
    }
    return ids;
  }

  // Prompt format: [STOP][TEXT]<sentence>[START]
  function encodePrompt(sentence, maxTextTokens = 256) {
    const textIds = encodeText(sentence);
    if (textIds.length > maxTextTokens) textIds.length = maxTextTokens;
    return [stopId, textId, ...textIds, startId];
  }

  return { encodeText, encodePrompt, unkId, textId, startId, stopId };
}
