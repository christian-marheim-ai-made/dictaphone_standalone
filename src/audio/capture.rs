//! Microphone capture via `cpal`.
//!
//! cpal's `Stream` is not `Send` and must live on the thread that created it, so recording runs on a
//! dedicated OS thread: it builds the input stream, and the audio callback appends samples to a
//! shared buffer and tracks a peak level (for the UI meter). Device/config facts are sent back to
//! the caller over a channel so the API can report them without touching the non-`Send` stream.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

/// Facts about the active capture, resolved once the stream is running.
#[derive(Clone, Debug)]
pub struct CaptureInfo {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
}

/// The raw result of a recording (interleaved, device-native rate/channels).
pub struct CapturedAudio {
    pub interleaved: Vec<f32>,
    pub info: CaptureInfo,
}

pub struct Recorder {
    buffer: Arc<Mutex<Vec<f32>>>,
    peak: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    info: CaptureInfo,
}

/// List available input device names (first entry is the system default when resolvable).
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    if let Some(def) = host.default_input_device() {
        if let Ok(n) = def.name() {
            names.push(n);
        }
    }
    if let Ok(devices) = host.input_devices() {
        for d in devices {
            if let Ok(n) = d.name() {
                if !names.contains(&n) {
                    names.push(n);
                }
            }
        }
    }
    names
}

impl Recorder {
    /// Start recording from `device_name` (or the default input if `None`). `max_secs` bounds the
    /// captured buffer so a forgotten recording can't grow without limit.
    pub fn start(device_name: Option<String>, max_secs: u64) -> Result<Recorder> {
        let buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
        let peak = Arc::new(AtomicU32::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::channel::<Result<CaptureInfo>>();

        let thread_buffer = buffer.clone();
        let thread_peak = peak.clone();
        let thread_stop = stop.clone();
        let thread_paused = paused.clone();

        let handle = std::thread::spawn(move || {
            run_capture(device_name, max_secs, thread_buffer, thread_peak, thread_stop, thread_paused, tx);
        });

        // Wait for the thread to resolve the device and start the stream (or fail).
        let info = rx
            .recv()
            .map_err(|_| anyhow!("capture thread exited before starting"))??;

        Ok(Recorder { buffer, peak, stop, paused, handle: Some(handle), info })
    }

    /// Pause or resume capture. While paused the input stream is stopped, so no samples accumulate —
    /// a pause simply drops out of the recording (no silence inserted).
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn info(&self) -> &CaptureInfo {
        &self.info
    }

    /// Current peak level in [0,1], reset on read (a simple decaying meter).
    pub fn peak_level(&self) -> f32 {
        f32::from_bits(self.peak.swap(0, Ordering::Relaxed))
    }

    /// Signal the capture thread to stop and join it. Idempotent (safe to call again from Drop).
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    /// Stop recording and return the captured audio.
    pub fn stop(mut self) -> CapturedAudio {
        self.shutdown();
        let interleaved = std::mem::take(&mut *self.buffer.lock().unwrap());
        CapturedAudio { interleaved, info: self.info.clone() }
    }
}

// Guarantees the capture thread is stopped and the microphone released on ANY drop path — including
// an error early-return in the API handler before `stop()` is ever called (which would otherwise
// leak the thread and keep the mic open for the life of the process).
impl Drop for Recorder {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_capture(
    device_name: Option<String>,
    max_secs: u64,
    buffer: Arc<Mutex<Vec<f32>>>,
    peak: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    tx: mpsc::Sender<Result<CaptureInfo>>,
) {
    let host = cpal::default_host();
    let device = match pick_device(&host, device_name.as_deref()) {
        Some(d) => d,
        None => {
            let _ = tx.send(Err(anyhow!("no input device available")));
            return;
        }
    };

    let supported = match device.default_input_config() {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(Err(anyhow!("no default input config: {e}")));
            return;
        }
    };

    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.config();
    let channels = config.channels;
    let sample_rate = config.sample_rate.0;
    let device_name = device.name().unwrap_or_else(|_| "unknown".to_string());
    let max_samples = (max_secs as usize)
        .saturating_mul(sample_rate as usize)
        .saturating_mul(channels.max(1) as usize);

    let stream = match build_stream(
        sample_format,
        &device,
        &config,
        buffer,
        peak,
        max_samples,
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = tx.send(Err(e));
            return;
        }
    };

    if let Err(e) = stream.play() {
        let _ = tx.send(Err(anyhow!("failed to start stream: {e}")));
        return;
    }

    let info = CaptureInfo { device_name, sample_rate, channels };
    let _ = tx.send(Ok(info));

    // Keep the (non-Send) stream alive on this thread until asked to stop, honoring pause/resume.
    let mut playing = true;
    while !stop.load(Ordering::Relaxed) {
        let want_paused = paused.load(Ordering::Relaxed);
        if want_paused && playing {
            let _ = stream.pause();
            playing = false;
        } else if !want_paused && !playing {
            let _ = stream.play();
            playing = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    drop(stream);
}

fn pick_device(host: &cpal::Host, name: Option<&str>) -> Option<cpal::Device> {
    if let Some(name) = name {
        if let Ok(devices) = host.input_devices() {
            for d in devices {
                if d.name().map(|n| n == name).unwrap_or(false) {
                    return Some(d);
                }
            }
        }
    }
    host.default_input_device()
}

fn build_stream(
    format: SampleFormat,
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    buffer: Arc<Mutex<Vec<f32>>>,
    peak: Arc<AtomicU32>,
    max_samples: usize,
) -> Result<cpal::Stream> {
    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, buffer, peak, max_samples),
        SampleFormat::I16 => build_typed::<i16>(device, config, buffer, peak, max_samples),
        SampleFormat::U16 => build_typed::<u16>(device, config, buffer, peak, max_samples),
        other => Err(anyhow!("unsupported sample format: {other:?}")),
    }
}

fn build_typed<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    buffer: Arc<Mutex<Vec<f32>>>,
    peak: Arc<AtomicU32>,
    max_samples: usize,
) -> Result<cpal::Stream>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    let err_fn = |e| tracing::error!("input stream error: {e}");
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            if let Ok(mut buf) = buffer.lock() {
                let mut local_peak = 0.0f32;
                for &s in data {
                    let f: f32 = f32::from_sample(s);
                    if buf.len() < max_samples {
                        buf.push(f);
                    }
                    let a = f.abs();
                    if a > local_peak {
                        local_peak = a;
                    }
                }
                // Atomic max: non-negative f32 bit patterns order monotonically as u32, so this is
                // correct and can't clobber the reader's swap-to-0 reset (unlike a load-then-store).
                peak.fetch_max(local_peak.to_bits(), Ordering::Relaxed);
            }
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}
