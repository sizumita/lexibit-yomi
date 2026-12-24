//! Line-oriented native runner. Optional patches apply in argument order.
#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    use lexibit_runtime::Engine;
    use std::{
        fs,
        io::{self, BufRead, Write},
        time::Instant,
    };
    let mut args = std::env::args().skip(1);
    let usage = "usage: yomi DICTIONARY.lyx MODEL.lbq [PATCH.lyx ...] < sentences.txt";
    let file = |s: String| fs::read(&s).map_err(|e| format!("{s}: {e}"));
    let start = Instant::now();
    let mut engine = Engine::load(
        &file(args.next().ok_or(usage)?)?,
        &file(args.next().ok_or(usage)?)?,
    )?;
    if std::env::var_os("LEXIBIT_NO_SLASH_PRIOR").is_some() {
        engine.disable_slash_prior();
    }
    for patch in args {
        engine.patch(&file(patch)?)?;
    }
    let elapsed = start.elapsed().as_micros();
    let mut times = Vec::new();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let text = line.map_err(|e| e.to_string())?;
        let t = Instant::now();
        let output = engine.read(&text)?;
        times.push(t.elapsed().as_nanos() as u64);
        serde_json::to_writer(&mut stdout, &output).map_err(|e| e.to_string())?;
        stdout
            .write_all(b"\n")
            .and_then(|_| stdout.flush())
            .map_err(|e| e.to_string())?;
    }
    if std::env::var_os("LEXIBIT_TIMING").is_some() {
        eprintln!("{}", serde_json::json!({"load_us":elapsed,"read_ns":times}));
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
