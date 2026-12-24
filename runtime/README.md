# lexibit-runtime

Compact, zero-dependency (beyond `serde` / `lzma-rust2` / `crc32fast`) Rust inference runtime for **LexiBit-Yomi** — Japanese katakana reading, accent-phrase boundary, accent nucleus, and 4-level per-mora pitch prediction for both **native CLI / library** and **WebAssembly (`wasm32-unknown-unknown`)**.

- Pretrained models & lexicon: [`sizumita/lexibit-yomi`](https://huggingface.co/sizumita/lexibit-yomi) on Hugging Face
- Browser / `chibi-tts` npm package: [`packages/chibi-runtime-lexibit`](../packages/chibi-runtime-lexibit)

## Quick start (CLI)

Download the compressed lexicon (`1.30 MB`) and quantized weights (`1.40 MB` standard or `589 KB` fast) from Hugging Face:

```sh
BASE="https://huggingface.co/sizumita/lexibit-yomi/resolve/main"
curl -sLO "$BASE/dictionary.lyx"
curl -sLO "$BASE/lexibit-runtime/lexibit-yomi-standard.lbq"
```

Build and run the line-oriented native CLI (`yomi`):

```sh
cargo build --locked --release --manifest-path runtime/Cargo.toml --bin yomi
printf '%s\n' 'ケーキの1/4を食べた。' '会議は1/4に開催。' '黄金郷の宝物館で北西端の値を見る。' \
  | runtime/target/release/yomi dictionary.lyx lexibit-yomi-standard.lbq
```

Optional runtime user-dictionary patches (`.lyx`) can be appended as extra positional arguments:

```sh
runtime/target/release/yomi dictionary.lyx lexibit-yomi-standard.lbq patch.lyx < sentences.txt
```

## Library usage

Add `lexibit-runtime` as a Git dependency in your `Cargo.toml`:

```toml
[dependencies]
lexibit-runtime = { git = "https://github.com/sizumita/lexibit-yomi" }
```

```rust
use lexibit_runtime::Engine;

fn main() -> Result<(), String> {
    let dict = std::fs::read("dictionary.lyx").map_err(|e| e.to_string())?;
    let model = std::fs::read("lexibit-yomi-standard.lbq").map_err(|e| e.to_string())?;
    let mut engine = Engine::load(&dict, &model)?;

    let out = engine.read("ケーキの1/4を食べた。")?;
    println!("reading:    {}", out.reading);    // ケーキノヨンブンノイチオタベタ
    println!("boundaries: {:?}", out.boundaries);
    println!("accents:    {:?}", out.accents);
    println!("pitch:      {:?}", out.pitch);

    // Optional runtime user-dictionary overlay (LYX1 patch)
    // engine.patch(&std::fs::read("patch.lyx").map_err(|e| e.to_string())?)?;
    Ok(())
}
```

## Building WebAssembly

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --locked --release --target wasm32-unknown-unknown --lib \
  --manifest-path runtime/Cargo.toml
```

This produces `runtime/target/wasm32-unknown-unknown/release/lexibit_runtime.wasm`, which is the exact `lexibit.wasm` binary shipped in [`packages/chibi-runtime-lexibit/runtime/lexibit.wasm`](../packages/chibi-runtime-lexibit/runtime/lexibit.wasm).

## Testing & Linting

```sh
cargo test --locked --release --manifest-path runtime/Cargo.toml
cargo clippy --locked --release --manifest-path runtime/Cargo.toml --all-targets -- -D warnings
```

## License

Runtime source code is licensed under **Apache-2.0** (`../LICENSE`). Model weights and lexicon artifacts on Hugging Face are licensed under **CC-BY-SA-4.0** (see `../notices/`).
