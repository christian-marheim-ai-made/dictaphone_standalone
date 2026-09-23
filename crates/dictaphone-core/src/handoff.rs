//! Text handoff (PLAN §2, D2): the approved text is written to `approved/<timestamp>-<id>.txt` and
//! copied to the clipboard. Nothing is ever sent anywhere automatically; this is the only way text
//! leaves the tool, and it is always an explicit, user-initiated action.

use chrono::Utc;
use uuid::Uuid;

use crate::config::Config;
use crate::transcript::model::{Approval, Layer};

/// Write the approved text to a file and copy it to the clipboard. The file is the durable handoff;
/// the clipboard copy is best-effort (its failure does not fail the approval). With
/// `config.clipboard` off (tests, headless use) the system clipboard is never touched.
pub fn write_and_copy(
    config: &Config,
    id: Uuid,
    text: &str,
    layer: Layer,
) -> anyhow::Result<(Approval, bool)> {
    write_and_copy_via(config, id, text, layer, copy_to_clipboard)
}

/// [`write_and_copy`] with the clipboard write injected, so a test can prove when it is (not) used.
fn write_and_copy_via(
    config: &Config,
    id: Uuid,
    text: &str,
    layer: Layer,
    copy: impl FnOnce(&str) -> bool,
) -> anyhow::Result<(Approval, bool)> {
    let dir = config.approved_dir();
    std::fs::create_dir_all(&dir)?;
    let ts = Utc::now();
    let short = &id.to_string()[..8];
    let file = dir.join(format!("{}-{}.txt", ts.format("%Y%m%d-%H%M%S"), short));
    std::fs::write(&file, text)?;

    let copied = if config.clipboard {
        let ok = copy(text);
        if !ok {
            tracing::warn!("clipboard copy failed; text was still written to {}", file.display());
        }
        ok
    } else {
        tracing::info!(file = %file.display(), "handoff: clipboard off (DICTAPHONE_CLIPBOARD=0); written to the file only");
        false
    };

    Ok((
        Approval {
            text: text.to_string(),
            source_layer: layer,
            approved_at: ts,
            file: file.display().to_string(),
        },
        copied,
    ))
}

fn copy_to_clipboard(text: &str) -> bool {
    let attempt = || -> Result<(), arboard::Error> {
        let mut clipboard = arboard::Clipboard::new()?;
        clipboard.set_text(text.to_string())?;
        Ok(())
    };
    attempt().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn config(dir: &std::path::Path, clipboard: bool) -> Config {
        let mut c = crate::skeleton::test_config(dir.to_path_buf());
        c.clipboard = clipboard;
        c
    }

    /// The suite must never overwrite the owner's clipboard: with the switch off, the clipboard
    /// write is not even attempted (the sink panics if it is), and the file is still the handoff.
    #[test]
    fn clipboard_off_never_touches_the_clipboard() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path(), false);
        let (approval, copied) = write_and_copy_via(&cfg, Uuid::new_v4(), "hei", Layer::Verbatim, |_| {
            panic!("the system clipboard was written with the switch off")
        })
        .unwrap();
        assert!(!copied);
        assert_eq!(std::fs::read_to_string(&approval.file).unwrap(), "hei");
    }

    /// With the switch on (the app's default), the approved text goes to the clipboard exactly once.
    #[test]
    fn clipboard_on_copies_the_approved_text_once() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path(), true);
        let calls = Cell::new(0);
        let (_, copied) = write_and_copy_via(&cfg, Uuid::new_v4(), "hei", Layer::Editorial, |t| {
            assert_eq!(t, "hei");
            calls.set(calls.get() + 1);
            true
        })
        .unwrap();
        assert!(copied);
        assert_eq!(calls.get(), 1);
    }
}
