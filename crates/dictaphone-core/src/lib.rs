//! Dictaphone core — a local, hardened speech-to-text dictaphone as an embeddable library.
//!
//! Everything that is not HTTP or UI lives here: microphone capture and import, normalization to
//! canonical 16 kHz mono, the recognition engines behind the [`engine::Transcriber`] seam, the
//! three-layer transcript model with its review flags, the voice memory, the job runner, handoff
//! and the accuracy benchmark. The `dictaphone` app crate (loopback HTTP API + web UI) is one
//! consumer; other Rust apps link this crate directly. See `docs/PLAN.md` and
//! `docs/PLAN-NORWEGIAN-INTEGRATION.md`.

pub mod audio;
pub mod bench;
pub mod config;
pub mod engine;
pub mod handoff;
pub mod jobs;
pub mod memory;
pub mod transcript;

#[cfg(test)]
mod skeleton;

pub use crate::engine::registry::Engines;

/// Build the engine registry `config` describes: every configured model, and which one serves each
/// language (the fake engine when no model is installed).
pub fn build_engines(config: &config::Config) -> Engines {
    Engines::from_config(config)
}
