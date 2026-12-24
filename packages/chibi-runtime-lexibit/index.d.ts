import type { FetchOptions } from "chibi-runtime";
import type { Layer1 } from "chibi-runtime/tts";

export type LexiBitVariant = "standard" | "fast";

export interface LexiBitPhrase {
  start: number;
  end: number;
  reading: string;
  moras: string[];
  accent: number;
  pitch: number[];
}

export interface LexiBitToken {
  start: number;
  end: number;
  kind: string;
  surface: string;
  reading: string;
  accent: number;
  join: number;
  cost: number;
  context: number;
}

export interface LexiBitOutput {
  text: string;
  reading: string;
  accents: number[];
  boundaries: number[];
  pitch: number[];
  unknowns: string[];
  phrases: LexiBitPhrase[];
  tokens: LexiBitToken[];
}

export interface LexiBitReader {
  /** Selected model variant ("standard" or "fast"). */
  readonly variant: LexiBitVariant;
  /** Active Wasm SIMD mode ("relaxed" or "simd128"). */
  readonly simd: string;
  /** Current linear WebAssembly memory size in bytes. */
  readonly memoryBytes: number;
  /** Raw LexiBit-Yomi prediction (reading, accent phrases, 4-level pitch, tokens). */
  read(sentence: string): LexiBitOutput;
  /** Marked kana string passed to `layer1` of chibi-runtime/tts (e.g. `ケーキノ/ヨンブンノ'イチオ/タ'ベタ`). */
  reading(sentence: string): string;
  /** What chibi-runtime/tts's `Speaker` asks of its reader; empty symbols when nothing is readable. */
  read_layer1(sentence: string): Layer1;
  /** Compile a user-dictionary patch TSV (`surface reading [accent] [join]`) into LYX1 bytes. */
  compilePatch(tsv: string): Uint8Array;
  /** Apply a compiled LYX1 patch or raw TSV string at runtime without reloading the model. */
  patch(patchOrTsv: string | Uint8Array | ArrayBuffer): Promise<void>;
  /** Remove all applied user-dictionary patches. */
  clearPatches(): void;
}

export interface LoadLexiBitOptions
  extends Pick<FetchOptions, "base" | "hub" | "revision" | "cache" | "progress"> {
  /** Model profile: `"standard"` (2.77M, 1.40 MB) or `"fast"` (1.10M, 589 KB). Defaults to `"standard"`. */
  variant?: LexiBitVariant;
  /** Optional pre-loaded `dictionary.lyx` bytes (bypasses network fetch). */
  dictionary?: Uint8Array | ArrayBuffer;
  /** Optional pre-loaded `.lbq` model bytes (bypasses network fetch). */
  model?: Uint8Array | ArrayBuffer;
  /** Optional user-dictionary patches (TSV strings or compiled LYX1 bytes) applied on load. */
  patches?: Array<string | Uint8Array | ArrayBuffer>;
}

/** Convert a LexiBit-Yomi output object into the marked kana string accepted by `chibi-runtime/tts`'s `layer1`. */
export declare function reading(output: LexiBitOutput, sentence?: string): string;

/**
 * Load LexiBit-Yomi as a `reader` for chibi-runtime/tts's `load("chibi-tts", { reader })`.
 * The WebAssembly runtime is bundled in this package; the lexicon (1.30 MB) and quantized weights
 * (1.40 MB standard / 589 KB fast) are fetched from `sizumita/lexibit-yomi` on Hugging Face (or `base`),
 * verified against `files.mjs`, and cached in Cache Storage.
 */
export declare function loadLexiBit(options?: LoadLexiBitOptions): Promise<LexiBitReader>;

export declare const files: {
  repository: string;
  revision: string;
  dictionary: { file: string; size: number; sha256: string };
  models: Record<LexiBitVariant, { file: string; size: number; sha256: string }>;
  wasm: { file: string; size: number; sha256: string };
};
