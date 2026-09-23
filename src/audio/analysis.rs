//! Cheap signal-level quality analysis (PLAN §5). Runs on the canonical 16 kHz mono samples before
//! recognition so an all-silent or badly-clipped recording is surfaced early, and provides the
//! ground-truth "is this segment actually silence?" signal the CLI's JSON can't give us.

use crate::transcript::model::QualityReport;

const SAMPLE_RATE: f32 = 16_000.0;
/// 20 ms frames.
const FRAME: usize = 320;
/// RMS below which a frame is considered non-speech.
const SPEECH_FLOOR: f32 = 0.015;
/// |sample| above this counts as clipping.
const CLIP_LEVEL: f32 = 0.98;

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Full-recording quality report.
pub fn analyze(samples16k: &[f32]) -> QualityReport {
    let len = samples16k.len();
    let duration_ms = (len as f32 / SAMPLE_RATE * 1000.0).round() as i64;
    let peak = samples16k.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let clip_count = samples16k.iter().filter(|s| s.abs() >= CLIP_LEVEL).count();
    let clipping_ratio = if len == 0 { 0.0 } else { clip_count as f32 / len as f32 };

    let mut speech_frames = 0usize;
    let mut total_frames = 0usize;
    for frame in samples16k.chunks(FRAME) {
        total_frames += 1;
        if rms(frame) > SPEECH_FLOOR {
            speech_frames += 1;
        }
    }
    let speech_ratio = if total_frames == 0 {
        0.0
    } else {
        speech_frames as f32 / total_frames as f32
    };

    QualityReport {
        duration_ms,
        rms: rms(samples16k),
        peak,
        clipping_ratio,
        speech_ratio,
        near_silent: speech_ratio < 0.02 || peak < 0.02,
        clipped: clipping_ratio > 0.005,
    }
}

/// Ground-truth non-speech proxy for a segment's time window, in [0,1] (1 = looks like silence).
/// Used to stand in for the model's `no_speech_prob`, which stock whisper-cli does not emit.
pub fn segment_no_speech_proxy(samples16k: &[f32], t0_ms: i64, t1_ms: i64) -> f32 {
    let len = samples16k.len() as i64;
    let start = ((t0_ms * SAMPLE_RATE as i64) / 1000).clamp(0, len);
    let end = ((t1_ms * SAMPLE_RATE as i64) / 1000).clamp(start, len);
    if end <= start {
        return 1.0;
    }
    let window = &samples16k[start as usize..end as usize];
    let r = rms(window);
    (1.0 - (r / 0.03).min(1.0)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_near_silent() {
        let q = analyze(&vec![0.0f32; 16_000]);
        assert!(q.near_silent);
        assert!(q.rms < 1e-6);
        assert_eq!(q.duration_ms, 1000);
    }

    #[test]
    fn loud_tone_is_speechy() {
        let s: Vec<f32> = (0..16_000)
            .map(|n| 0.5 * (2.0 * std::f32::consts::PI * 300.0 * n as f32 / SAMPLE_RATE).sin())
            .collect();
        let q = analyze(&s);
        assert!(!q.near_silent);
        assert!(q.speech_ratio > 0.9, "speech_ratio {}", q.speech_ratio);
    }

    #[test]
    fn silent_window_reads_as_no_speech() {
        let mut s = vec![0.0f32; 16_000];
        // put energy only in the first 500 ms
        for v in s.iter_mut().take(8_000) {
            *v = 0.4;
        }
        // window over the silent tail (500..1000 ms)
        assert!(segment_no_speech_proxy(&s, 500, 1000) > 0.6);
        // window over the loud head (0..500 ms)
        assert!(segment_no_speech_proxy(&s, 0, 500) < 0.4);
    }
}
