//! Audio import (Arc I): decode an uploaded audio file (MP3 / M4A-AAC / FLAC / WAV / OGG) into mono
//! f32 samples entirely in-process with `symphonia` — no ffmpeg, no external binary, no general
//! media decoder exposed to the network edge beyond this pure-Rust library.
//!
//! The result feeds the exact same normalization + job pipeline as a live recording: the caller
//! resamples to canonical 16 kHz mono and writes the WAV.

use anyhow::{bail, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decode arbitrary encoded audio bytes into interleaved-downmixed **mono f32** at the file's native
/// sample rate. `ext` is an optional filename-extension hint (e.g. "mp3") to speed up format probing.
pub fn decode_to_mono_f32(bytes: Vec<u8>, ext: Option<&str>) -> Result<(Vec<f32>, u32)> {
    let cursor = std::io::Cursor::new(bytes);
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = ext {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .context("unrecognized or unsupported audio format")?;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("file has no decodable audio track")?;
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("no decoder for this codec")?;

    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(16_000);
    let mut mono: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            // Clean end of stream.
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(e).context("reading audio packet"),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                let channels = spec.channels.count().max(1);
                let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                sbuf.copy_interleaved_ref(decoded);
                for frame in sbuf.samples().chunks(channels) {
                    let sum: f32 = frame.iter().sum();
                    mono.push(sum / channels as f32);
                }
            }
            // A single corrupt packet shouldn't abort the whole import.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e).context("decoding audio"),
        }
    }

    if mono.is_empty() {
        bail!("no audio samples were decoded");
    }
    Ok((mono, sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_stereo_wav_and_downmixes() {
        // Build a small stereo 8 kHz WAV in memory (L≈0.49, R=0) and decode it.
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for _ in 0..800 {
                w.write_sample(16_000i16).unwrap(); // left
                w.write_sample(0i16).unwrap(); // right
            }
            w.finalize().unwrap();
        }
        let (mono, rate) = decode_to_mono_f32(cursor.into_inner(), Some("wav")).unwrap();
        assert_eq!(rate, 8000);
        assert_eq!(mono.len(), 800, "one mono sample per stereo frame");
        let avg = mono.iter().sum::<f32>() / mono.len() as f32;
        assert!((avg - 0.244).abs() < 0.02, "downmix avg {avg}");
    }

    #[test]
    fn garbage_bytes_error_cleanly() {
        assert!(decode_to_mono_f32(vec![0u8; 64], Some("mp3")).is_err());
    }
}
