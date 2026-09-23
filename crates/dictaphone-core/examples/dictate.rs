//! Dictate from any Rust program — the whole integration surface in one short `main` (S4b).
//!
//! ```text
//! cargo run -p dictaphone-core --example dictate -- --file fixtures/bench/jfk.wav --lang no
//! cargo run -p dictaphone-core --example dictate -- --seconds 5 --lang en     (the default microphone)
//! ```
//!
//! With no engine configured it runs on the built-in fake engine. For real transcription set the
//! variables `run.ps1` sets (`DICTAPHONE_WHISPER_BIN` pointing at `bin\whisper-cpu\whisper-cli.exe`
//! never touches the GPU). Unless `DICTAPHONE_DATA` is set, it keeps its recordings and memory in
//! a temp folder, so trying it never touches your real data; it never writes your clipboard.

use std::time::Duration;

use dictaphone_core::config::Config;
use dictaphone_core::transcript::lang::Lang;
use dictaphone_core::Dictaphone;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let language = arg("--lang").map(|l| Lang::parse(&l).ok_or("--lang takes en, no or nn")).transpose()?;

    let mut config = Config::from_env();
    config.clipboard = false;
    if std::env::var_os("DICTAPHONE_DATA").is_none() {
        config.data_dir = std::env::temp_dir().join("dictaphone-example");
        config.memory_path = config.data_dir.join("memory.json");
    }
    let d = Dictaphone::open(config)?;

    let id = match arg("--file") {
        Some(path) => d.import(std::fs::read(&path)?, path.rsplit('.').next(), Some(path.as_str()), language)?,
        None => {
            let secs: u64 = arg("--seconds").map(|s| s.parse()).transpose()?.unwrap_or(5);
            let started = d.start(None, language)?;
            println!("recording {secs} s from {} …", started.device_name);
            std::thread::sleep(Duration::from_secs(secs));
            d.stop()?
        }
    };

    let meta = d.wait_ready(id, Duration::from_secs(600))?;
    let detail = d.detail(id)?;
    println!("[{} · {:?}] {}", meta.language, meta.state, detail.raw_text.unwrap_or_default());
    for flag in &meta.flags {
        println!("  {:?}: {}", flag.kind, flag.note);
    }
    Ok(())
}
