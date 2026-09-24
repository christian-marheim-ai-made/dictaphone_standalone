//! Cheap signal-level quality analysis (PLAN §5). Runs on the canonical 16 kHz mono samples before
//! recognition so an all-silent or badly-clipped recording is surfaced early, and provides the
//! ground-truth "is this segment actually silence?" signal the CLI's JSON can't give us.
//!
//! A segment's silence is judged against the recording's OWN speech level, never a fixed loudness
//! (SI-9): a quiet laptop mic delivers speech at a fifth of what a headset does, and a fixed
//! reference flagged 14 of 15 real-speech segments on the laptop as "possible non-speech". The
//! calibration (measured 2026-09-23 on the three laptop recordings, 15 real-speech segments and 9
//! gaps, see `docs/PLAN-NORWEGIAN-INTEGRATION.md` §11) is in the constants below. A whole recording
//! is near-silent only when less than 0.2 s of it is audible at all — however long the take, and
//! however little of it is speech (review 2026-09-24).

use crate::transcript::model::QualityReport;

const SAMPLE_RATE: f32 = 16_000.0;
/// 20 ms frames.
const FRAME: usize = 320;
/// Frame RMS above which a frame counts toward the reported `speech_ratio` metric (unchanged
/// meaning since the first build; no longer used for the near-silent decision).
const SPEECH_FLOOR: f32 = 0.015;
/// |sample| above this counts as clipping.
const CLIP_LEVEL: f32 = 0.98;

/// A frame this loud (RMS) is audible. Measured: real speech frames on the quiet laptop mic reach
/// 0.013–0.023, the room-noise gaps between words sit at 0.0009–0.0016, digital silence at 0.
const AUDIBLE: f32 = 0.004;
/// A recording is near-silent — recognition is skipped — when fewer than this many frames (0.2 s)
/// are audible. Counted, not a percentile of the take: a percentile made one short sentence in a
/// long take "near-silent" (4 s of speech in 60 s was never transcribed — review 2026-09-24).
const NEAR_SILENT_FRAMES: usize = 10;

/// A segment's loudness is its p90 frame RMS divided by the recording's speech level (p90 frame RMS
/// of the whole recording). Measured: real-speech segments 0.65–1.56, gaps 0.01–0.15. Linear ramp
/// between these two points: ≤ 0.10 → 1.0 (silence), ≥ 0.50 → 0.0 (speech). The Silence flag
/// (≥ 0.60) therefore fires below 0.26 ×, the stock-hallucination rule (≥ 0.40) below 0.34 ×.
const RATIO_SILENT: f32 = 0.10;
const RATIO_SPEECH: f32 = 0.50;

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

fn frame_rms(samples16k: &[f32]) -> Vec<f32> {
    samples16k.chunks(FRAME).map(rms).collect()
}

/// The `p`-th percentile (0–100) of `values` (nearest rank; 0 for an empty slice).
fn percentile(values: &[f32], p: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((p / 100.0) * (v.len() - 1) as f32).round() as usize;
    v[k.min(v.len() - 1)]
}

/// Full-recording quality report.
pub fn analyze(samples16k: &[f32]) -> QualityReport {
    let len = samples16k.len();
    let duration_ms = (len as f32 / SAMPLE_RATE * 1000.0).round() as i64;
    let peak = samples16k.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let clip_count = samples16k.iter().filter(|s| s.abs() >= CLIP_LEVEL).count();
    let clipping_ratio = if len == 0 { 0.0 } else { clip_count as f32 / len as f32 };

    let frames = frame_rms(samples16k);
    let speech_frames = frames.iter().filter(|&&r| r > SPEECH_FLOOR).count();
    let speech_ratio = if frames.is_empty() { 0.0 } else { speech_frames as f32 / frames.len() as f32 };
    let audible = frames.iter().filter(|&&r| r >= AUDIBLE).count();

    QualityReport {
        duration_ms,
        rms: rms(samples16k),
        peak,
        clipping_ratio,
        speech_ratio,
        near_silent: audible < NEAR_SILENT_FRAMES,
        clipped: clipping_ratio > 0.005,
        speech_level: speech_level(&frames),
    }
}

/// The recording's speech level. While speech fills most of the take, the p90 of all its frames
/// (the S1b calibration, unchanged). When it does not — a short sentence in a long take, pauses
/// dominating — the p90 of all frames is room noise, pauses would be judged against noise and
/// score as speech; then it is the p90 of the frames clearly above the noise floor (4× the take's
/// p5) instead (review 2026-09-24).
fn speech_level(frames: &[f32]) -> f32 {
    let gate = (percentile(frames, 5.0) * 4.0).max(1e-4);
    let voiced: Vec<f32> = frames.iter().copied().filter(|&r| r > gate).collect();
    if voiced.len() * 2 >= frames.len() || voiced.len() < NEAR_SILENT_FRAMES {
        percentile(frames, 90.0)
    } else {
        percentile(&voiced, 90.0)
    }
}

/// Judges "is this stretch of the recording silence?" relative to the recording's own speech level.
/// Built once per recording (it holds the 20 ms frame loudness), then asked per segment.
pub struct SilenceProxy {
    frames: Vec<f32>,
    speech_level: f32,
}

impl SilenceProxy {
    pub fn new(samples16k: &[f32]) -> Self {
        let frames = frame_rms(samples16k);
        let speech_level = speech_level(&frames);
        SilenceProxy { frames, speech_level }
    }

    /// The recording's speech level (see [`speech_level`]).
    pub fn speech_level(&self) -> f32 {
        self.speech_level
    }

    /// Non-speech likelihood of `[t0_ms, t1_ms)` in [0,1] (1 = looks like silence). Stands in for
    /// the model's `no_speech_prob`, which stock whisper-cli does not emit.
    pub fn no_speech(&self, t0_ms: i64, t1_ms: i64) -> f32 {
        let n = self.frames.len() as i64;
        let a = (t0_ms / 20).clamp(0, n);
        let b = ((t1_ms + 19) / 20).clamp(a, n);
        if b <= a || self.speech_level <= 1e-4 {
            return 1.0; // an empty window, or a recording with no signal at all
        }
        let level = percentile(&self.frames[a as usize..b as usize], 90.0);
        let ratio = level / self.speech_level;
        ((RATIO_SPEECH - ratio) / (RATIO_SPEECH - RATIO_SILENT)).clamp(0.0, 1.0)
    }
}

/// One-off convenience over [`SilenceProxy`] (rebuilds the frame table on every call — the job
/// runner builds one proxy per recording instead).
pub fn segment_no_speech_proxy(samples16k: &[f32], t0_ms: i64, t1_ms: i64) -> f32 {
    SilenceProxy::new(samples16k).no_speech(t0_ms, t1_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random noise in [-amp, amp] (a tiny LCG; no dependency).
    fn noise(n: usize, amp: f32, seed: u32) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn tone(n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / SAMPLE_RATE).sin()).collect()
    }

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

    /// The laptop case in miniature: speech at a tenth of a headset's level with room noise between
    /// words. The fixed 0.03 reference called the speech 0.77 "non-speech"; relative, it is speech.
    #[test]
    fn quiet_speech_is_speech_and_room_noise_between_it_is_silence() {
        let mut s = tone(32_000, 0.014); // 2 s of quiet "speech" (rms ≈ 0.01)
        s.extend(noise(16_000, 0.0015, 7)); // 1 s of room noise (rms ≈ 0.0009)
        s.extend(tone(16_000, 0.014));
        let p = SilenceProxy::new(&s);
        assert!(p.no_speech(0, 2000) < 0.40, "quiet speech {}", p.no_speech(0, 2000));
        assert!(p.no_speech(2000, 3000) >= 0.60, "room noise {}", p.no_speech(2000, 3000));
        assert!(!analyze(&s).near_silent, "a quiet recording with speech in it is not near-silent");
    }

    #[test]
    fn room_noise_alone_is_near_silent() {
        let q = analyze(&noise(48_000, 0.0015, 11));
        assert!(q.near_silent, "3 s of room noise at rms≈0.0009 must not be sent to the recognizer");
    }

    #[test]
    fn an_empty_window_or_a_signal_free_recording_is_silence() {
        let p = SilenceProxy::new(&vec![0.0f32; 16_000]);
        assert_eq!(p.no_speech(0, 1000), 1.0);
        let p = SilenceProxy::new(&tone(16_000, 0.3));
        assert_eq!(p.no_speech(500, 500), 1.0, "zero-length window");
        assert_eq!(p.no_speech(0, 1000), 0.0);
    }
}
