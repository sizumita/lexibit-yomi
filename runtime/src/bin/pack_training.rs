//! Convert NFKC text<TAB>katakana lines into a contiguous training shard.
#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lexibit_runtime::pack_training::pack;
    use std::{env, fs, io, path::Path};

    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dictionary, prefix] = args.as_slice() else {
        return Err("usage: pack_training DICTIONARY.lyx PREFIX < readings.tsv".into());
    };
    let stats = pack(
        &fs::read(dictionary)?,
        io::stdin().lock(),
        Path::new(prefix),
    )?;
    eprintln!("{}", serde_json::to_string(&stats)?);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
