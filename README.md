# LexiBit-Yomi

Compact, offline Japanese grapheme-to-phoneme (G2P) and pitch-accent frontend for TTS.  
LexiBit-Yomi predicts katakana readings, accentual phrase boundaries, accent nuclei, and 4-level mora pitch tracks from Japanese text—running natively in Rust or in browsers/Node.js via WebAssembly SIMD.

Pre-trained quantized models (`standard` 1.40 MB / `fast` 589 KB) and the compressed dictionary (`dictionary.lyx`, 1.30 MB) are hosted on Hugging Face: **[sizumita/lexibit-yomi](https://huggingface.co/sizumita/lexibit-yomi)**.

## Packages & Crates

| Path | Description |
| --- | --- |
| [`runtime/`](runtime/) | Self-contained Rust inference crate (`lexibit-runtime`), CLI (`yomi`), and WebAssembly SIMD target (`lexibit.wasm` + `lexibit.mjs`) |
| [`packages/chibi-runtime-lexibit/`](packages/chibi-runtime-lexibit/) | Drop-in `chibi-runtime` / `chibi-tts` reader adapter (mirrors `chibi-runtime-mecari`) |
| [`notices/`](notices/) | Third-party dataset and dictionary license notices |

## Quickstart with `chibi-runtime` / `chibi-tts`

```js
import { load } from "chibi-runtime/tts";
import { loadLexiBit } from "chibi-runtime-lexibit";

const reader = await loadLexiBit(); // default: standard; or { variant: "fast" }
const speaker = await load("chibi-tts", { reader });
const audio = await speaker.speak("今日は良い天気ですね。");
```

See [`packages/chibi-runtime-lexibit/README.md`](packages/chibi-runtime-lexibit/README.md) for options (`variant`, `patch`, `cache`, `progress`, runtime patching, and Layer-1 helpers).

## Quickstart with Rust CLI & Library

Download the dictionary and model from Hugging Face:

```sh
curl -sLO https://huggingface.co/sizumita/lexibit-yomi/resolve/main/dictionary.lyx
curl -sLO https://huggingface.co/sizumita/lexibit-yomi/resolve/main/lexibit-runtime/lexibit-yomi-standard.lbq

printf '%s\n' '東京大学へ、3本。' 'ケーキの1/4を食べた。' \
  | cargo run --locked --release --manifest-path runtime/Cargo.toml --bin yomi -- \
      dictionary.lyx lexibit-yomi-standard.lbq
```

See [`runtime/README.md`](runtime/README.md) for Rust library usage, WebAssembly SIMD builds, and tests.

## Building & Testing

```sh
# Rust unit & integration tests + Clippy
cargo test --locked --release --manifest-path runtime/Cargo.toml
cargo clippy --locked --release --manifest-path runtime/Cargo.toml --all-targets -- -D warnings

# WebAssembly (SIMD128)
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --locked --release --target wasm32-unknown-unknown --lib \
  --manifest-path runtime/Cargo.toml

# chibi-runtime-lexibit package tests
cd packages/chibi-runtime-lexibit && npm install && npm test
```

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE).  
Pre-trained weights and dictionary data incorporate third-party resources; see [`notices/`](notices/) and [`packages/chibi-runtime-lexibit/NOTICE.txt`](packages/chibi-runtime-lexibit/NOTICE.txt) for details.
