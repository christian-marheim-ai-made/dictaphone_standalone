//! Text handoff (PLAN §2, D2): the approved text is written to `approved/<timestamp>-<id>.txt` and
//! copied to the clipboard. Nothing is ever sent anywhere automatically; this is the only way text
//! leaves the tool, and it is always an explicit, user-initiated action.

use chrono::Utc;
use uuid::Uuid;

use crate::config::Config;
use crate::transcript::model::{Approval, Layer};

/// Write the approved text to a file and copy it to the clipboard. The file is the durable handoff;
/// the clipboard copy is best-effort (its failure does not fail the approval).
pub fn write_and_copy(
    config: &Config,
    id: Uuid,
    text: &str,
    layer: Layer,
) -> anyhow::Result<(Approval, bool)> {
    let dir = config.approved_dir();
    std::fs::create_dir_all(&dir)?;
    let ts = Utc::now();
    let short = &id.to_string()[..8];
    let file = dir.join(format!("{}-{}.txt", ts.format("%Y%m%d-%H%M%S"), short));
    std::fs::write(&file, text)?;

    let copied = copy_to_clipboard(text);
    if !copied {
        tracing::warn!("clipboard copy failed; text was still written to {}", file.display());
    }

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
