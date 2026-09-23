//! Audio: microphone capture, WAV normalization to the canonical 16 kHz mono format, and cheap
//! signal-quality analysis.

pub mod analysis;
pub mod capture;
pub mod decode;
pub mod wav;
