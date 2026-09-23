//! WAV writing and format normalization.
//!
//! Captured audio (any device rate, mono/stereo, f32) is normalized to the one canonical format
//! every recognizer expects: **16 kHz mono PCM16** (PLAN §3). Resampling is a small Lanczos kernel
//! rather than a dependency — the sinc window is itself the anti-aliasing low-pass, so downsampling
//! 48 kHz → 16 kHz does not alias, and it is easy to unit-test.

use std::path::Path;

use anyhow::{Context, Result};

use crate::config::CANONICAL_SAMPLE_RATE;

/// Downmix interleaved multi-channel f32 samples to mono by averaging channels.
pub fn downmix_to_mono(interleaved: &[f32], channels: u16) -> Vec<f32> {
    let ch = channels.max(1) as usize;
    if ch == 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            acc += interleaved[f * ch + c];
        }
        out.push(acc / ch as f32);
    }
    out
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let pix = std::f64::consts::PI * x;
        pix.sin() / pix
    }
}

/// Lanczos kernel of lobe count `a`.
fn lanczos(x: f64, a: f64) -> f64 {
    if x.abs() < a {
        sinc(x) * sinc(x / a)
    } else {
        0.0
    }
}

/// Resample mono f32 `input` from `fs_in` to 16 kHz using Lanczos-3 interpolation. Passthrough when
/// already at 16 kHz. When downsampling the kernel is stretched by the rate ratio so it band-limits
/// to the output Nyquist (anti-aliasing).
///
/// Position/index/weight arithmetic is done in **f64**: f32 represents integers exactly only up to
/// 2^24 (~5.8 min at 48 kHz), beyond which sample indices snap to even values and the kernel would
/// silently collapse toward a boxcar on the tail of a long dictation. Only the final sample is f32.
pub fn resample_to_16k(input: &[f32], fs_in: u32) -> Vec<f32> {
    let fs_out = CANONICAL_SAMPLE_RATE;
    if fs_in == fs_out || input.is_empty() {
        return input.to_vec();
    }
    let ratio = fs_out as f64 / fs_in as f64; // < 1 for downsampling
    let a = 3.0f64;
    // Stretch the kernel in input space when downsampling so it low-passes at fs_out/2.
    let scale = if ratio < 1.0 { 1.0 / ratio } else { 1.0 };
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    let n = input.len() as i64;
    for i in 0..out_len {
        // Position in input-sample space for this output sample.
        let x = i as f64 / ratio;
        let left = (x - a * scale).floor() as i64;
        let right = (x + a * scale).ceil() as i64;
        let mut acc = 0.0f64;
        let mut norm = 0.0f64;
        let mut j = left;
        while j <= right {
            if j >= 0 && j < n {
                let w = lanczos((x - j as f64) / scale, a);
                acc += input[j as usize] as f64 * w;
                norm += w;
            }
            j += 1;
        }
        out.push(if norm.abs() > 1e-12 { (acc / norm) as f32 } else { 0.0 });
    }
    out
}

/// Convert a raw interleaved capture into canonical 16 kHz mono f32.
pub fn to_canonical(interleaved: &[f32], channels: u16, fs_in: u32) -> Vec<f32> {
    let mono = downmix_to_mono(interleaved, channels);
    resample_to_16k(&mono, fs_in)
}

fn f32_to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

/// Write mono f32 samples (assumed already at 16 kHz) as a 16 kHz mono PCM16 WAV file.
pub fn write_wav_pcm16(path: &Path, samples16k_mono: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: CANONICAL_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("creating WAV {}", path.display()))?;
    for &s in samples16k_mono {
        writer.write_sample(f32_to_i16(s))?;
    }
    writer.finalize().context("finalizing WAV")?;
    Ok(())
}

/// Read a 16 kHz mono PCM16 WAV back into f32 samples (used by the job pipeline for analysis).
pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("opening WAV {}", path.display()))?;
    let spec = reader.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    // Downmix + resample defensively in case the file isn't already canonical.
    Ok(to_canonical(&raw, spec.channels, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_when_already_16k() {
        let s = vec![0.1, -0.2, 0.3, -0.4];
        assert_eq!(resample_to_16k(&s, 16_000), s);
    }

    #[test]
    fn downsample_length_is_ratio_correct() {
        let input = vec![0.0f32; 48_000]; // 1 second at 48 kHz
        let out = resample_to_16k(&input, 48_000);
        // ~16000 samples (allow rounding slack).
        assert!((out.len() as i64 - 16_000).abs() <= 2, "got {}", out.len());
    }

    #[test]
    fn preserves_a_low_frequency_sine() {
        // 200 Hz sine at 48 kHz, downsampled to 16 kHz, should still look like a 200 Hz sine.
        let fs = 48_000u32;
        let f = 200.0f32;
        let input: Vec<f32> = (0..fs)
            .map(|n| (2.0 * std::f32::consts::PI * f * n as f32 / fs as f32).sin())
            .collect();
        let out = resample_to_16k(&input, fs);
        // Peak amplitude should be preserved to within a few percent (ignore edge transients).
        let mid = &out[1000..out.len() - 1000];
        let peak = mid.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.9 && peak < 1.1, "peak {peak}");
    }

    #[test]
    fn downmix_averages_channels() {
        // stereo: L=1.0, R=0.0 -> mono 0.5
        let interleaved = vec![1.0, 0.0, 1.0, 0.0];
        let mono = downmix_to_mono(&interleaved, 2);
        assert_eq!(mono, vec![0.5, 0.5]);
    }

    #[test]
    fn attenuates_tone_above_output_nyquist() {
        // A 12 kHz tone at 48 kHz is above the 8 kHz output Nyquist. The anti-aliasing kernel must
        // reject it, not fold it down to a full-amplitude 4 kHz alias (which is what a broken
        // scale would do).
        let fs = 48_000u32;
        let f = 12_000.0f32;
        let input: Vec<f32> = (0..fs)
            .map(|n| (2.0 * std::f32::consts::PI * f * n as f32 / fs as f32).sin())
            .collect();
        let out = resample_to_16k(&input, fs);
        let mid = &out[800..out.len() - 800];
        let rms = (mid.iter().map(|v| v * v).sum::<f32>() / mid.len() as f32).sqrt();
        assert!(rms < 0.35, "above-Nyquist tone should be attenuated, rms={rms}");
    }

    #[test]
    fn upsamples_preserving_a_sine() {
        // 8 kHz -> 16 kHz: exercises the ratio>1 (upsampling) branch.
        let fs = 8_000u32;
        let f = 200.0f32;
        let input: Vec<f32> = (0..fs)
            .map(|n| (2.0 * std::f32::consts::PI * f * n as f32 / fs as f32).sin())
            .collect();
        let out = resample_to_16k(&input, fs);
        assert!((out.len() as i64 - 16_000).abs() <= 2, "len {}", out.len());
        let mid = &out[1000..out.len() - 1000];
        let peak = mid.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.9 && peak < 1.1, "peak {peak}");
    }
}
