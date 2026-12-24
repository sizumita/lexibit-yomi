# chibi-runtime-lexibit

[LexiBit-Yomi](https://huggingface.co/sizumita/lexibit-yomi) as the reader of `chibi-tts` in [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime), in place of `chibi-yomi`.

```sh
npm install chibi-runtime chibi-runtime-lexibit
```

```js
import { load } from "chibi-runtime/tts";
import { loadLexiBit } from "chibi-runtime-lexibit";

const speaker = await load("chibi-tts", {
  reader: await loadLexiBit(), // variant: "standard" (default, 1.40 MB) or "fast" (589 KB)
});

const { audio, sampleRate } = speaker.speak("ケーキの1/4を食べた。", { voice: "mio" });
```

## How loading works

- The WebAssembly inference engine (`runtime/lexibit.wasm`, 374 KB) and JS bridge (`runtime/lexibit.mjs`, `runtime/bridge.mjs`) are **bundled inside this package**, so no fetched JS is ever evaluated (works under CSP `'wasm-unsafe-eval'`).
- The compressed LOUDS lexicon (`dictionary.lyx`, 1.30 MB) and quantized weights (`1.40 MB` standard / `589 KB` fast) are fetched from [`sizumita/lexibit-yomi`](https://huggingface.co/sizumita/lexibit-yomi) at the commit pinned in `files.mjs`, verified by size and SHA-256 via `chibi-runtime`'s `fetchChecked`, and kept in Cache Storage.
- All standard `chibi-runtime` fetch options work identically to `chibi-runtime-mecari`:
  - `variant`: `"standard"` (default, `v11-full`, 2.77M params) or `"fast"` (`v10b-fast`, 1.10M params)
  - `base`: self-hosted folder laid out as `<base>/lexibit-yomi/...`
  - `hub`: Hugging Face mirror URL
  - `cache`: `false` to skip Cache Storage
  - `progress`: `(fraction: number) => void` combined download progress (0 to 1)
  - `patches`: optional array of TSV strings or compiled LYX1 `Uint8Array` user-dictionary overlays

## Runtime user dictionary patches

Override domain terms or proper names on the fly without retraining:

```js
const reader = await loadLexiBit();
await reader.patch("星詠社 ホシヨミシャ 3\n日本橋 ニッポンバシ 3\n");
const speaker = await load("chibi-tts", { reader });
```

## Reader API

- `reader.read_layer1(sentence)` — returns `{ symbols, pitch }` for `chibi-runtime/tts` `Speaker`
- `reader.reading(sentence)` — returns the accent-marked kana string passed to `layer1`
- `reader.read(sentence)` — returns the full LexiBit-Yomi output (`reading`, `boundaries`, `accents`, `pitch`, `phrases`, `tokens`, `unknowns`)
- `await reader.patch(tsvOrBytes)` / `reader.compilePatch(tsv)` / `reader.clearPatches()`

## Licenses

- Runtime & bridge code: Apache-2.0 (`LICENSE`).
- Lexicon & model weights: CC-BY-SA-4.0 (see `NOTICE.txt` for third-party dictionary & corpus attributions).
