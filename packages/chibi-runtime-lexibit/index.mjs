// LexiBit-Yomi (https://huggingface.co/sizumita/lexibit-yomi) as the reader of chibi-tts
// in chibi-runtime, in place of chibi-yomi:
//
//   import { load } from "chibi-runtime/tts";
//   import { loadLexiBit } from "chibi-runtime-lexibit";
//
//   const speaker = await load("chibi-tts", { reader: await loadLexiBit() });
//
// The WebAssembly runtime and JS bridge are bundled in ./runtime/. The compressed lexicon
// (1.30 MB) and quantized weights (1.40 MB standard / 589 KB fast) are fetched from Hugging
// Face (or `base`), verified against files.mjs (size + SHA-256), and stored in Cache Storage.

import { fetchBytes, fetchChecked } from "chibi-runtime";
import { layer1 } from "chibi-runtime/tts";
import files from "./files.mjs";
import { createYomi } from "./runtime/lexibit.mjs";
import { lexibitToLayer1, toSpoken } from "./runtime/bridge.mjs";

const HUB = "https://huggingface.co";
const trimmed = (url) => String(url).replace(/\/+$/, "");

function asBytes(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  return null;
}

function resolveUrl(file, { base, hub = HUB, revision = files.revision }) {
  if (base) return `${trimmed(base)}/lexibit-yomi/${file}`;
  return `${trimmed(hub)}/${files.repository}/resolve/${revision}/${file}`;
}

/**
 * Convert a raw LexiBit-Yomi output object into the marked kana string that chibi-runtime/tts's
 * `layer1` accepts directly (with long vowels rendered as `ー`, e.g. `トーキョーニ/イコー`).
 */
export function reading(output, sentence = "") {
  const converted = lexibitToLayer1(output, sentence || output?.text || "", layer1);
  return converted.marked ?? "";
}

/**
 * Load LexiBit-Yomi as a `reader` for chibi-runtime/tts's `load("chibi-tts", { reader })`.
 *
 * Fetches `dictionary.lyx` and the chosen model (`"standard"` or `"fast"`) from `base`
 * (`<base>/lexibit-yomi/...`) or Hugging Face (`hub`), checks size & SHA-256 against `files.mjs`,
 * and caches them in Cache Storage unless `cache` is `false`.
 */
export async function loadLexiBit({
  variant = "standard",
  base,
  hub = HUB,
  revision = files.revision,
  cache,
  progress,
  dictionary,
  model,
  patches = [],
} = {}) {
  const modelSpec = files.models[variant];
  if (!modelSpec) {
    throw new Error(`Unknown LexiBit-Yomi variant "${variant}"; expected "standard" or "fast"`);
  }

  const dictOverride = dictionary ? asBytes(dictionary) : null;
  const modelOverride = model ? asBytes(model) : null;

  const specs = [
    dictOverride ? null : files.dictionary,
    modelOverride ? null : modelSpec,
  ];
  const totalBytes = specs.reduce((sum, spec) => sum + (spec ? spec.size : 0), 0);
  const received = [0, 0];
  const report = (idx, fraction) => {
    if (!progress || !totalBytes || !specs[idx]) return;
    received[idx] = fraction * specs[idx].size;
    progress((received[0] + received[1]) / totalBytes);
  };

  const [wasmBytes, dictBytes, modelBytes] = await Promise.all([
    fetchBytes(new URL(`./runtime/${files.wasm.file}`, import.meta.url)),
    dictOverride
      ? Promise.resolve(dictOverride)
      : fetchChecked(
          resolveUrl(files.dictionary.file, { base, hub, revision }),
          files.dictionary,
          { cache, progress: (f) => report(0, f) },
        ).then((b) => {
          report(0, 1);
          return b;
        }),
    modelOverride
      ? Promise.resolve(modelOverride)
      : fetchChecked(
          resolveUrl(modelSpec.file, { base, hub, revision }),
          modelSpec,
          { cache, progress: (f) => report(1, f) },
        ).then((b) => {
          report(1, 1);
          return b;
        }),
  ]);

  const engine = await createYomi({
    wasm: wasmBytes,
    dictionary: dictBytes,
    model: modelBytes,
  });

  for (const p of patches) {
    const bytes = typeof p === "string" ? engine.compilePatch(p) : asBytes(p);
    if (!bytes) throw new Error("Each patch must be a TSV string or Uint8Array");
    await engine.patch(bytes);
  }

  return {
    variant,
    simd: engine.simd,
    get memoryBytes() {
      return engine.memoryBytes;
    },
    read(sentence) {
      return engine.read(sentence);
    },
    reading(sentence) {
      const raw = engine.read(sentence);
      return reading(raw, sentence);
    },
    read_layer1(sentence) {
      const raw = engine.read(sentence);
      const converted = lexibitToLayer1(raw, sentence, layer1);
      if (!converted.symbols || !converted.symbols.length) {
        return { symbols: [], pitch: [] };
      }
      return { symbols: converted.symbols, pitch: converted.pitch };
    },
    compilePatch(tsv) {
      return engine.compilePatch(tsv);
    },
    async patch(patchOrTsv) {
      const bytes = typeof patchOrTsv === "string" ? engine.compilePatch(patchOrTsv) : asBytes(patchOrTsv);
      if (!bytes) throw new Error("patch expects a TSV string or Uint8Array");
      await engine.patch(bytes);
    },
    clearPatches() {
      engine.clearPatches();
    },
  };
}

export { files, lexibitToLayer1, toSpoken };
