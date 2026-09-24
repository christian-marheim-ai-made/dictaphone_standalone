//! A stand-in for whisper.cpp's `whisper-server`, for the resident engine's tests (no model, no
//! GPU). It speaks the slice of HTTP the resident engine uses — `GET /health`, `POST /inference`
//! (multipart) — and answers with a small verbose_json in the language the request asked for.
//!
//! Like the real server it takes `-m <model> --host … --port … -t …`; the "model" file is a text file
//! of `key=value` lines that tells this fake how to behave, so tests running in parallel never share
//! state:
//!
//! * `load_ms=N`   — sleep before binding the port (the real server loads its model first)
//! * `die_after=N` — exit after answering N inference requests (a crash)
//! * `detect=en`   — the language it reports having heard (`en`, `no`, …)
//! * `infer_ms=N`  — take N ms to answer each inference (a long transcription)
//! * `exit_at_start=1` — count the start, then exit at once (a server that cannot start)
//!
//! Every start appends a line to `<model>.starts`, so a test can count how many servers ran, and
//! every inference appends one to `<model>.requests` — `transcribe language=no table=false` or
//! `detect table=true` — so a test can see what each model was asked for.
//! Like the real server (measured 2026-09-24): `detect_language=true` identifies the language and
//! returns no text; `no_language_probabilities=true` leaves the language fields out.
//! `--version` answers like `whisper-cli` does — unless a `<this exe>.noversion` file sits beside
//! the executable, in which case it rejects the flag and prints usage, exactly like the real
//! `whisper-server` 1.9.1 (measured 2026-09-24: "error: unknown argument: --version", exit 0).
//! Extra modes for the job-object test: `--sleep` (sleep forever) and `--jobobject-demo <file>`
//! (start a `--sleep` child bound to this process's lifetime, write its pid to `<file>`, sleep).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version") {
        let exe = std::env::current_exe().unwrap();
        if std::path::PathBuf::from(format!("{}.noversion", exe.display())).exists() {
            eprintln!("error: unknown argument: --version\n\nusage: {} [options]", exe.display());
            return;
        }
        println!("whisper.cpp version: fake");
        return;
    }
    if args.iter().any(|a| a == "--sleep") {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    if let Some(file) = arg(&args, "--jobobject-demo") {
        // Never waited on by design: the test kills THIS process and checks the child dies with it.
        #[allow(clippy::zombie_processes)]
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--sleep")
            .spawn()
            .expect("spawn the sleeping child");
        let bound = dictaphone_core::engine::jobobject::bind_to_app_lifetime(&child);
        std::fs::write(&file, format!("{} {}", child.id(), bound)).unwrap();
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    let model = arg(&args, "-m").expect("-m <model>");
    let port: u16 = arg(&args, "--port").and_then(|p| p.parse().ok()).expect("--port <n>");
    let settings: HashMap<String, String> = std::fs::read_to_string(&model)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect();
    let num = |k: &str| settings.get(k).and_then(|v| v.parse::<u64>().ok());

    let mut starts = std::fs::OpenOptions::new().create(true).append(true).open(format!("{model}.starts")).unwrap();
    writeln!(starts, "start pid {}", std::process::id()).unwrap();
    if num("exit_at_start").is_some_and(|n| n > 0) {
        eprintln!("fake whisper-server: failing at start on purpose");
        std::process::exit(5);
    }
    eprintln!("fake whisper-server: loading {model}");
    std::thread::sleep(Duration::from_millis(num("load_ms").unwrap_or(0)));

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind");
    eprintln!("fake whisper-server: listening on {port}");
    let detect = settings.get("detect").cloned().unwrap_or_else(|| "en".into());
    let infer_ms = num("infer_ms").unwrap_or(0);
    let die_after = num("die_after");
    let mut served = 0u64;
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if handle(stream, &detect, &model, infer_ms) {
            served += 1;
            if die_after.is_some_and(|n| served >= n) {
                eprintln!("fake whisper-server: dying after {served} request(s)");
                std::process::exit(3);
            }
        }
    }
}

/// Serve one request; returns true when it was an inference.
fn handle(mut stream: TcpStream, detect: &str, model: &str, infer_ms: u64) -> bool {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return false,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let length: usize = head
        .lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().to_string()))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    while buf.len() < header_end + length {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
    let body = &buf[header_end..];
    let request_line = head.lines().next().unwrap_or_default();

    let (status, json, inference) = if request_line.starts_with("GET /health") {
        ("200 OK", r#"{"status":"ok"}"#.to_string(), false)
    } else if request_line.starts_with("POST /inference") {
        let language = field(body, "language").unwrap_or_else(|| "en".into());
        let table = field(body, "no_language_probabilities").as_deref() != Some("true");
        let detect_only = field(body, "detect_language").as_deref() == Some("true");
        let line = if detect_only { format!("detect table={table}") } else { format!("transcribe language={language} table={table}") };
        if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{model}.requests")) {
            let _ = writeln!(log, "{line}");
        }
        std::thread::sleep(Duration::from_millis(infer_ms));
        ("200 OK", verbose_json(&language, detect, table, detect_only), true)
    } else {
        ("404 Not Found", r#"{"error":"not found"}"#.to_string(), false)
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
        json.len()
    );
    let _ = stream.flush();
    inference
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// A text field's value from a multipart body.
fn field(body: &[u8], name: &str) -> Option<String> {
    let marker = format!("name=\"{name}\"\r\n\r\n");
    let start = find(body, marker.as_bytes())? + marker.len();
    let end = find(&body[start..], b"\r\n")? + start;
    Some(String::from_utf8_lossy(&body[start..end]).to_string())
}

fn full_name(code: &str) -> &'static str {
    match code {
        "no" => "norwegian",
        "nn" => "nynorsk",
        "sv" => "swedish",
        "da" => "danish",
        _ => "english",
    }
}

fn verbose_json(language: &str, detect: &str, table: bool, detect_only: bool) -> String {
    let lang_fields = if table {
        format!(r#","detected_language":"{}","detected_language_probability":0.95,"language_probabilities":{{"{detect}":0.95,"xx":0.05}}"#, full_name(detect))
    } else {
        String::new()
    };
    if detect_only {
        // The real server answers in the language it detected, with no text.
        return format!(r#"{{"task":"transcribe","language":"{}","duration":3.0,"text":"","segments":[]{lang_fields}}}"#, full_name(detect));
    }
    let text = match language {
        "no" => "Dette er en test fra den falske serveren.",
        "nn" => "Dette er ein test frå den falske serveren.",
        _ => "This is a test from the fake server.",
    };
    let full = full_name(language);
    let words: Vec<String> = text
        .split(' ')
        .map(|w| format!(r#"{{"word":" {w}","start":0.5,"end":0.9,"t_dtw":-1,"probability":0.93}}"#))
        .collect();
    format!(
        r#"{{"task":"transcribe","language":"{full}","duration":3.0,"text":" {text}","segments":[{{"id":0,"text":" {text}","start":0.5,"end":2.9,"tokens":[1,2,3],"words":[{}],"temperature":0.0,"avg_logprob":-0.12,"no_speech_prob":0.02}}]{lang_fields}}}"#,
        words.join(",")
    )
}
