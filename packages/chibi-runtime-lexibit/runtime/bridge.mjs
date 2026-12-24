// Bridge between LexiBit-Yomi Wasm output and chibi-tts Layer-1 (ja-l1-1),
// plus helpers to normalize chibi-yomi Layer-1 back into displayable phrases and WAV.

const MORA_RE = /[^ァィゥェォャュョヮンッー][ァィゥェォャュョヮ]?|[ァィゥェォャュョヮンッー]/gu;
const PAUSE_CHARS = /[\r\n、。！？!?,;:…—―「」『』（）()\[\]【】]/u;
const SPACE_ONLY_RE = /^[ \t\u3000]+$/u;
const ALNUM_RE = /[A-Za-z0-9]/;
const KANJI_RE = /[\u3400-\u4dbf\u4e00-\u9fff々]/u;

const O_ROW = new Set([
  "オ", "コ", "ゴ", "ソ", "ゾ", "ト", "ド", "ノ", "ホ", "ボ", "ポ", "モ", "ヨ", "ロ", "ヲ",
  "キョ", "ギョ", "ショ", "ジョ", "チョ", "ニョ", "ヒョ", "ビョ", "ピョ", "ミョ", "リョ",
  "フォ", "ウォ", "ヴォ", "ツォ", "クォ", "グォ", "テョ", "デョ", "フョ",
]);
const E_ROW = new Set([
  "エ", "ケ", "ゲ", "セ", "ゼ", "テ", "デ", "ネ", "ヘ", "ベ", "ペ", "メ", "レ", "ヱ",
  "シェ", "ジェ", "チェ", "フェ", "ウェ", "ヴェ", "ツェ", "イェ", "クェ", "グェ", "キェ", "ギェ", "ニェ", "ヒェ", "ビェ", "ピェ", "ミェ", "リェ",
]);

const PHONE_TO_KANA = {
  a: "ア", i: "イ", u: "ウ", e: "エ", o: "オ",
  ka: "カ", ki: "キ", ku: "ク", ke: "ケ", ko: "コ",
  ga: "ガ", gi: "ギ", gu: "グ", ge: "ゲ", go: "ゴ",
  sa: "サ", shi: "シ", si: "スィ", su: "ス", se: "セ", so: "ソ",
  za: "ザ", ji: "ジ", zi: "ズィ", zu: "ズ", ze: "ゼ", zo: "ゾ",
  ta: "タ", chi: "チ", ti: "ティ", tsu: "ツ", tu: "トゥ", te: "テ", to: "ト",
  da: "ダ", di: "ディ", du: "ドゥ", de: "デ", do: "ド",
  na: "ナ", ni: "ニ", nu: "ヌ", ne: "ネ", no: "ノ",
  ha: "ハ", hi: "ヒ", fu: "フ", he: "ヘ", ho: "ホ",
  ba: "バ", bi: "ビ", bu: "ブ", be: "ベ", bo: "ボ",
  pa: "パ", pi: "ピ", pu: "プ", pe: "ペ", po: "ポ",
  ma: "マ", mi: "ミ", mu: "ム", me: "メ", mo: "モ",
  ya: "ヤ", yu: "ユ", ye: "イェ", yo: "ヨ",
  ra: "ラ", ri: "リ", ru: "ル", re: "レ", ro: "ロ",
  wa: "ワ", wi: "ウィ", we: "ウェ", wo: "ウォ",
  va: "ヴァ", vi: "ヴィ", vu: "ヴ", ve: "ヴェ", vo: "ヴォ",
  fa: "ファ", fi: "フィ", fe: "フェ", fo: "フォ",
  fya: "フャ", fyu: "フュ", fyo: "フョ",
  tsa: "ツァ", tsi: "ツィ", tse: "ツェ", tso: "ツォ",
  kya: "キャ", kyu: "キュ", kyo: "キョ", kye: "キェ",
  gya: "ギャ", gyu: "ギュ", gyo: "ギョ", gye: "ギェ",
  sha: "シャ", shu: "シュ", sho: "ショ", she: "シェ",
  ja: "ジャ", ju: "ジュ", jo: "ジョ", je: "ジェ",
  cha: "チャ", chu: "チュ", cho: "チョ", che: "チェ",
  nya: "ニャ", nyu: "ニュ", nyo: "ニョ", nye: "ニェ",
  hya: "ヒャ", hyu: "ヒュ", hyo: "ヒョ", hye: "ヒェ",
  bya: "ビャ", byu: "ビュ", byo: "ビョ", bye: "ビェ",
  pya: "ピャ", pyu: "ピュ", pyo: "ピョ", pye: "ピェ",
  mya: "ミャ", myu: "ミュ", myo: "ミョ", mye: "ミェ",
  rya: "リャ", ryu: "リュ", ryo: "リョ", rye: "リェ",
  tya: "テャ", tyu: "テュ", tyo: "テョ",
  dya: "デャ", dyu: "デュ", dyo: "デョ",
  kwa: "クァ", kwi: "クィ", kwe: "クェ", kwo: "クォ",
  gwa: "グァ", gwi: "グィ", gwe: "グェ", gwo: "グォ",
  N: "ン", cl: "ッ",
};

const MORA_ENDS = new Set(["a", "i", "u", "e", "o", "N", "cl"]);
const BOUNDARIES = new Set(["<bos>", "<eos>", "<sp>", "_", "?", "!"]);

export function splitMoras(kana) {
  if (!kana) return [];
  return kana.match(MORA_RE) ?? [];
}

const KANA_OR_ASCII_ONLY_RE = /^[\u30a0-\u30ff\u0020-\u007e]+$/u;
const HIRAGANA_ONLY_RE = /^[\u3041-\u3096]+$/u;
const NON_COALESCE_PREV_PARTICLES = new Set(["を", "の", "と", "も"]);

// Wa-row godan verb forms ending in o-row + う (pronounced [o u], not [o:]).
const WA_GODAN_OU_RE =
  /(?:思う|問う|追う|沿う|襲う|覆う|装う|纏う|呪う|揃う|潤う|誘う|迷う|通う|漂う|憩う|集う|繕う|負う|請う|乞う|添う|酔う|雇う|背負う|おもう|まよう|かよう|さそう|そろう|のろう|おそう|よそう|まとう|うるおう|ただよう|つどう|つくろう|やとう|せおう)$/u;

// Wa-row godan kanji stems if ever split right before a standalone 「う」 token.
const WA_GODAN_STEM_END_RE = /[思問追沿襲覆装纏呪揃潤誘迷通漂憩集繕負請乞添酔雇]$/u;

// Native compound nouns with morpheme-boundary o+u or e+i (not coalesced into a long vowel).
const NON_LONG_OU_RE = /(?:子牛|小牛|子馬|小馬|小売り|小売|小唄|小歌|小宇宙|小腕)/u;
const NON_LONG_EI_RE =
  /(?:毛糸|手入れ|手痛い|手一杯|出入り口|出入口|寝息|寝入り|目一杯|絵入り|根入れ|けいと|ていれ|ていたい|ていっぱい|でいりぐち|でいり|ねいき|ねいり|めいっぱい)/u;

/**
 * Infer chibi-tts long-vowel flags per mora from LexiBit-Yomi's token stream.
 *
 * Rules:
 * - O-row + ウ -> long [o:] for Japanese words (kanji & hiragana), including
 *   ありがとう / おはよう / そう / もう / どう / きょう / きのう / 行こう / しよう,
 *   and cross-token volitional/conjectural 「う」 (でしょ|う, ましょ|う, だろ|う).
 *   Excludes Wa-row godan verbs (思う / 問う / 追う / 揃う / 通う / 迷う ...) and
 *   native compound-boundary nouns (子牛 / 小売り ...), plus katakana/ASCII loanwords.
 * - E-row + イ -> long [e:] within Japanese tokens (both kanji and hiragana:
 *   先生 / せんせい / 英語 / えいが / 綺麗 / きれい / 丁寧 / ていねい),
 *   never across token boundaries (so 話し|て|い|ます stays [t e i]),
 *   and never for katakana/ASCII loanwords (プレイ / メイク / AI) or native
 *   compound boundaries (毛糸 / 手入れ / 出入り口 / 寝息 / 目一杯).
 */
function inferLongFlags(out) {
  const phraseEnds = new Set((out.phrases ?? []).map((p) => p.end));
  const flags = [];
  let prevTok = null;
  let prevLastMora = "";

  for (const tok of out.tokens ?? []) {
    const reading = tok.reading ?? "";
    if (!reading) {
      prevTok = null;
      prevLastMora = "";
      continue;
    }
    const moras = splitMoras(reading);
    const surface = tok.surface ?? "";
    const isForeign = KANA_OR_ASCII_ONLY_RE.test(surface);
    const isWaGodanOu = surface.endsWith("う") && WA_GODAN_OU_RE.test(surface);
    const isNonLongOu = NON_LONG_OU_RE.test(surface);
    const isNonLongEi = NON_LONG_EI_RE.test(surface);
    const samePhraseAsPrev =
      prevTok !== null &&
      prevTok.end === tok.start &&
      !phraseEnds.has(prevTok.end);

    for (let i = 0; i < moras.length; i++) {
      let isLong = false;
      const cur = moras[i];
      if (i === 0) {
        // Cross-token volitional/conjectural 「う」 (e.g. でしょ|う, ましょ|う, だろ|う, ありがと|う)
        // or split hiragana long-vowel word inside the same accent phrase (e.g. れい|ぞ|うこ).
        const prevSurf = prevTok?.surface ?? "";
        const crossVolitional = surface === "う";
        const crossHiraganaOu =
          surface.startsWith("う") &&
          HIRAGANA_ONLY_RE.test(surface) &&
          HIRAGANA_ONLY_RE.test(prevSurf) &&
          !NON_COALESCE_PREV_PARTICLES.has(prevSurf);
        if (
          samePhraseAsPrev &&
          cur === "ウ" &&
          O_ROW.has(prevLastMora) &&
          (crossVolitional || crossHiraganaOu) &&
          !WA_GODAN_STEM_END_RE.test(prevSurf)
        ) {
          isLong = true;
        }
      } else {
        const prev = moras[i - 1];
        const isLast = i === moras.length - 1;
        if (!isForeign) {
          if (cur === "ウ" && O_ROW.has(prev)) {
            if (!(isLast && isWaGodanOu) && !isNonLongOu) {
              isLong = true;
            }
          } else if (cur === "イ" && E_ROW.has(prev)) {
            if (!isNonLongEi) {
              isLong = true;
            }
          }
        }
      }
      flags.push(isLong);
    }
    prevTok = tok;
    prevLastMora = moras[moras.length - 1] ?? "";
  }
  return flags;
}

function sanitizeKana(mora) {
  return mora.replace(/ヵ/gu, "カ").replace(/ヶ/gu, "ガ").replace(/[^ァ-ヺー]/gu, "");
}

/**
 * Apply inferred long-vowel flags to a LexiBit-Yomi output so spoken long vowels
 * render with 「ー」 (e.g. モウドウシヨウモナイ -> モードーシヨーモナイ),
 * matching the pronunciation passed to chibi-tts.
 */
export function toSpoken(out) {
  if (!out || !out.phrases || !out.phrases.length) {
    return { reading: out?.reading ?? "", phrases: out?.phrases ?? [], long: [] };
  }
  const long = inferLongFlags(out);
  const totalMoras = out.phrases.reduce(
    (sum, p) => sum + p.moras.map(sanitizeKana).filter(Boolean).length,
    0,
  );
  const useLong = long.length === totalMoras ? long : [];
  let cursor = 0;
  const phrases = out.phrases.map((p) => {
    const moras = p.moras.map((m) => {
      const clean = sanitizeKana(m);
      if (!clean) return m;
      const isLong = Boolean(useLong[cursor++]);
      return isLong ? "ー" : clean;
    });
    return { ...p, moras, reading: moras.join("") };
  });
  return {
    reading: phrases.map((p) => p.reading).join(""),
    phrases,
    long: useLong,
  };
}

/**
 * Convert a LexiBit-Yomi output object into marked kana string + chibi-tts Layer-1.
 */
export function lexibitToLayer1(out, sentence, layer1Fn) {
  if (!out || !out.phrases || !out.phrases.length) {
    return { symbols: [], pitch: [], marked: "", spokenReading: "", spokenPhrases: [] };
  }
  const chars = Array.from(out.text ?? sentence ?? "");
  const pausePositions = new Set();
  for (const tok of out.tokens ?? []) {
    if (tok.kind === "pause") {
      const surf = tok.surface ?? "";
      if (SPACE_ONLY_RE.test(surf)) continue;
      // Avoid inserting silence for dots inside identifiers like Next.js or example.com
      if (
        surf === "." &&
        tok.start > 0 &&
        tok.end < chars.length &&
        ALNUM_RE.test(chars[tok.start - 1] ?? "") &&
        ALNUM_RE.test(chars[tok.end] ?? "")
      ) {
        continue;
      }
      for (let i = tok.start; i < tok.end; i++) pausePositions.add(i);
    }
  }

  const spoken = toSpoken(out);
  const rawPhraseTotal = out.phrases.reduce(
    (sum, p) => sum + p.moras.map(sanitizeKana).filter(Boolean).length,
    0,
  );
  const hasLongFlags = spoken.long.length === rawPhraseTotal;
  let longCursor = 0;

  const cleanedPhrases = [];
  for (let idx = 0; idx < out.phrases.length; idx++) {
    const p = out.phrases[idx];
    const cleanMoras = p.moras.map(sanitizeKana).filter(Boolean);
    if (!cleanMoras.length) continue;

    const cleanLongs = cleanMoras.map(() => (hasLongFlags ? Boolean(spoken.long[longCursor++]) : false));

    let hasPauseBefore = false;
    if (cleanedPhrases.length > 0) {
      const prevRaw = out.phrases[cleanedPhrases[cleanedPhrases.length - 1].rawIdx];
      for (let pos = prevRaw.end; pos < p.start; pos++) {
        if (pausePositions.has(pos) || PAUSE_CHARS.test(chars[pos] ?? "")) {
          hasPauseBefore = true;
          break;
        }
      }
    }

    let accent = Math.min(p.accent ?? 0, cleanMoras.length);

    // layer1.mjs parses each phrase independently and rejects 「ー」 with no preceding vowel/ン.
    // If a phrase starts with 「ー」 across a non-pause boundary (e.g. ト/ーヤマ), attach it to the
    // end of the previous phrase; otherwise drop any leading 「ー」 before the first anchor mora.
    while (cleanMoras.length > 0 && cleanMoras[0] === "ー") {
      const m = cleanMoras.shift();
      const l = cleanLongs.shift();
      if (accent > 0) accent = Math.max(0, accent - 1);
      if (cleanedPhrases.length > 0 && !hasPauseBefore) {
        const prev = cleanedPhrases[cleanedPhrases.length - 1];
        if (prev.moras.some((x) => x !== "ッ" && x !== "ー")) {
          prev.moras.push(m);
          prev.longs.push(l);
        }
      }
    }

    // Guard against 「ッー...」 at the start of a phrase (still no vowel/ン before 「ー」).
    let seenAnchor = false;
    const filteredMoras = [];
    const filteredLongs = [];
    for (let i = 0; i < cleanMoras.length; i++) {
      const m = cleanMoras[i];
      if (m === "ー" && !seenAnchor) {
        if (accent > filteredMoras.length) accent = Math.max(0, accent - 1);
        continue;
      }
      if (m !== "ッ" && m !== "ー") seenAnchor = true;
      filteredMoras.push(m);
      filteredLongs.push(cleanLongs[i]);
    }
    if (!filteredMoras.length) continue;

    cleanedPhrases.push({
      rawIdx: idx,
      end: p.end,
      moras: filteredMoras,
      longs: filteredLongs,
      accent: Math.min(accent, filteredMoras.length),
      hasPauseBefore,
    });
  }

  const parts = [];
  const totalMoras = [];
  const totalLongs = [];
  for (let i = 0; i < cleanedPhrases.length; i++) {
    const cur = cleanedPhrases[i];
    if (parts.length > 0) {
      parts.push(cur.hasPauseBefore ? "_" : "/");
    }

    // At sentence end or before a pause, a final-mora drop (k == n, n > 1) has no following mora to fall onto.
    const nextIsBoundary = i + 1 === cleanedPhrases.length || cleanedPhrases[i + 1].hasPauseBefore;
    const accent = cur.accent;
    if (accent > 0 && !(accent === cur.moras.length && cur.moras.length > 1 && nextIsBoundary)) {
      parts.push(
        cur.moras.slice(0, accent).join("") +
          "'" +
          cur.moras.slice(accent).join(""),
      );
    } else {
      parts.push(cur.moras.join(""));
    }
    totalMoras.push(...cur.moras);
    totalLongs.push(...cur.longs);
  }

  const marked = parts.join("");
  if (!marked) return { symbols: [], pitch: [], marked: "", spokenReading: "", spokenPhrases: [] };

  const useLong = hasLongFlags && totalLongs.length === totalMoras.length ? totalLongs : [];
  const layer = layer1Fn(marked, { sentence: sentence ?? out.text ?? "", long: useLong });
  return {
    ...layer,
    marked,
    spokenReading: spoken.reading,
    spokenPhrases: spoken.phrases,
  };
}

/**
 * Convert a chibi-tts Layer-1 object ({ symbols, pitch }) into the same
 * phrase/mora/4-level-pitch representation used for visual comparison.
 */
export function layer1ToDisplay(layer, rawText = "") {
  if (!layer || layer.error || !Array.isArray(layer.symbols) || !layer.symbols.length) {
    return {
      text: rawText,
      reading: "",
      phrases: [],
      pitch: [],
      error: layer?.error ?? null,
    };
  }

  const phrases = [];
  let units = [];
  let rawLevels = [];
  let onset = "";

  const flush = (sep) => {
    if (!units.length) return;
    let fallIdx = rawLevels.indexOf(3);
    if (fallIdx < 0) {
      for (let i = 0; i + 1 < rawLevels.length; i++) {
        if (rawLevels[i] >= 2 && rawLevels[i + 1] <= 1) {
          fallIdx = i;
          break;
        }
      }
    }
    const accent = fallIdx >= 0 ? fallIdx + 1 : 0;
    // Preserve exact 4-level display (0: post-drop low, 1: initial low, 2: high, 3: nucleus)
    const displayPitch = rawLevels.map((lvl, i) => {
      if (lvl === 3) return 3;
      if (accent > 0 && i >= accent) return 0;
      if (accent > 0 && i === accent - 1) return 3;
      return lvl >= 2 ? 2 : 1;
    });
    phrases.push({
      reading: units.join(""),
      moras: units,
      accent,
      pitch: displayPitch,
      rawPitch: rawLevels,
      separatorAfter: sep,
    });
    units = [];
    rawLevels = [];
  };

  for (let i = 0; i < layer.symbols.length; i++) {
    const sym = layer.symbols[i];
    const lvl = layer.pitch[i];
    if (BOUNDARIES.has(sym)) {
      onset = "";
      flush(sym === "_" ? "_" : sym === "<sp>" ? "/" : "");
    } else if (MORA_ENDS.has(sym)) {
      const key = onset + sym;
      let kana = PHONE_TO_KANA[key] ?? `<${key}>`;
      // Visually preserve long vowel symbol when identical vowel repeats within a phrase
      // (avoid turning a following particle like オ after コ+ー into a second ー).
      if (
        !onset &&
        units.length > 0 &&
        units[units.length - 1] !== "ー" &&
        ["a", "i", "u", "e", "o"].includes(sym)
      ) {
        const prevKey = layer.symbols[i - 1];
        if (prevKey === sym) {
          kana = "ー";
        }
      }
      units.push(kana);
      rawLevels.push(lvl);
      onset = "";
    } else {
      onset = sym;
    }
  }
  flush("");

  return {
    text: rawText,
    reading: phrases.map((p) => p.reading).join(""),
    phrases,
    pitch: phrases.flatMap((p) => p.pitch),
    error: null,
  };
}

/**
 * Compute reading / pitch comparison statistics between two display results.
 */
export function compareDisplays(a, b) {
  const morasA = a.phrases.flatMap((p) => p.moras);
  const morasB = b.phrases.flatMap((p) => p.moras);
  const norm = (m) => m.replace(/ー/g, "");
  const sameReading = a.reading === b.reading;
  // Normalize 0 (post-drop L) and 1 (initial L) to 1 (L), keep 2 (H) and 3 (F/nucleus) distinct
  const normLevel = (v) => (v <= 1 ? 1 : v);
  const pitchA = a.phrases.flatMap((p) => p.pitch.map(normLevel));
  const pitchB = b.phrases.flatMap((p) => p.pitch.map(normLevel));

  let pitchAgreement = null;
  let pitchDiffIndices = new Set();
  if (morasA.length > 0 && morasA.length === morasB.length) {
    let same = 0;
    for (let i = 0; i < morasA.length; i++) {
      if (pitchA[i] === pitchB[i]) same++;
      else pitchDiffIndices.add(i);
    }
    pitchAgreement = same / morasA.length;
  }

  return {
    sameReading,
    sameReadingLoose: norm(a.reading) === norm(b.reading),
    moraCountA: morasA.length,
    moraCountB: morasB.length,
    phraseCountA: a.phrases.length,
    phraseCountB: b.phrases.length,
    pitchAgreement,
    pitchDiffIndices,
  };
}

/**
 * Encode 24 kHz mono Float32Array into a 16-bit PCM WAV Blob.
 */
export function encodeWav(samples, sampleRate = 24000) {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}
