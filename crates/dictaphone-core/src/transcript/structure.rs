//! Think-aloud structuring: split a dictation into loose context vs the authoritative request,
//! using a spoken **marker phrase** ("so what I want you to do…").
//!
//! Deterministic by design — no model selects the "important part"; the split point is exactly
//! where you said the marker. Matching is over punctuation/case-normalized word sequences, so
//! whisper's rendering ("So, what I want you to do is…") still matches the configured phrase.
//! When several markers occur (people restate), the **last** one wins.

use serde::Serialize;

// The default marker phrases live in each language's pack (`transcript::lang`, e.g. "so what i want
// you to do", "så det jeg vil at du skal gjøre", "så det eg vil at du skal gjere") and are seeded into
// the voice memory, where they stay editable. This module only matches whatever list it is given.

#[derive(Clone, Debug, Serialize)]
pub struct StructuredText {
    /// Everything spoken before the marker (may be empty).
    pub context: String,
    /// Everything from the marker onward — the marker sentence reads naturally, so it is kept.
    pub request: String,
    /// The configured marker phrase that matched.
    pub marker: String,
    /// A formatted editorial draft combining the two sections.
    pub draft: String,
}

/// Lowercase + strip surrounding punctuation (same word-core notion as flags/memory).
fn core(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')'))
        .to_lowercase()
}

struct Word {
    /// Char offset of the word's first character in the full text.
    start: usize,
    key: String,
}

fn tokenize(full: &str) -> Vec<Word> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut start = 0usize;
    for (ci, c) in full.chars().enumerate() {
        if c.is_whitespace() {
            if !cur.is_empty() {
                words.push(Word { start, key: core(&cur) });
                cur.clear();
            }
        } else {
            if cur.is_empty() {
                start = ci;
            }
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        words.push(Word { start, key: core(&cur) });
    }
    words
}

fn marker_keys(marker: &str) -> Vec<String> {
    marker.split_whitespace().map(core).filter(|k| !k.is_empty()).collect()
}

/// Find where the request starts: the LAST occurrence of any configured marker (ties broken toward
/// the longer marker). Returns (char offset of the marker's first word, the matching marker).
fn find_split(text: &str, markers: &[String]) -> Option<(usize, String)> {
    let words = tokenize(text);
    if words.is_empty() {
        return None;
    }
    // (index of the match's last word, marker length in words, char start, marker). The match that
    // ENDS last wins, so a restatement beats an earlier statement; when two matches end on the same
    // word, one marker is a suffix of the other ("så det jeg vil at du skal gjøre" contains "det jeg
    // vil at du skal gjøre") and the longer one wins — otherwise its leading word ("Så") would be
    // split off into the context.
    let mut best: Option<(usize, usize, usize, String)> = None;
    for marker in markers {
        let keys = marker_keys(marker);
        if keys.is_empty() || keys.len() > words.len() {
            continue;
        }
        // Last occurrence of this marker's word sequence.
        for i in (0..=(words.len() - keys.len())).rev() {
            if (0..keys.len()).all(|j| words[i + j].key == keys[j]) {
                let cand = (i + keys.len() - 1, keys.len(), words[i].start, marker.clone());
                let better = match &best {
                    None => true,
                    Some((end, len, _, _)) => cand.0 > *end || (cand.0 == *end && cand.1 > *len),
                };
                if better {
                    best = Some(cand);
                }
                break;
            }
        }
    }
    best.map(|(_, _, s, m)| (s, m))
}

/// Split `text` at the last marker into context + request and format an editorial draft.
/// Returns `None` when no configured marker occurs in the text.
pub fn structure_text(text: &str, markers: &[String]) -> Option<StructuredText> {
    let (split, marker) = find_split(text, markers)?;
    let chars: Vec<char> = text.chars().collect();
    let context: String = chars[..split].iter().collect::<String>().trim().to_string();
    let request: String = chars[split..].iter().collect::<String>().trim().to_string();
    if request.is_empty() {
        return None;
    }
    let draft = if context.is_empty() {
        request.clone()
    } else {
        format!(
            "# Context (spoken thinking — loose, non-binding)\n{context}\n\n# Request (authoritative)\n{request}"
        )
    };
    Some(StructuredText { context, request, marker, draft })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn markers() -> Vec<String> {
        crate::transcript::lang::all_default_markers()
    }

    #[test]
    fn bokmal_and_nynorsk_markers_split_norwegian_dictation() {
        let bm = "Jeg tenker høyt om cache-designet, kanskje Redis er overkill. \
                  Så det jeg vil at du skal gjøre er å starte med et enkelt map i minnet.";
        let s = structure_text(bm, &markers()).expect("bokmål marker");
        assert_eq!(s.marker, "så det jeg vil at du skal gjøre");
        assert!(s.context.starts_with("Jeg tenker høyt"));
        assert!(s.request.starts_with("Så det jeg vil at du skal gjøre"));

        // What Nynorsk mode writes for a Bergensk speaker saying "så det eg vil at du ska gjere".
        let nn = "Eg tenkjer høgt her. Så, det eg vil at du skal gjere, er å starte med eit map.";
        let s = structure_text(nn, &markers()).expect("nynorsk marker despite the commas");
        assert_eq!(s.marker, "så det eg vil at du skal gjere");
        assert_eq!(s.context, "Eg tenkjer høgt her.");
    }

    #[test]
    fn a_marker_nested_inside_a_longer_one_does_not_split_off_its_first_word() {
        // The owner's own marker list may nest phrases in any language.
        let markers = vec!["what i want you to do".to_string(), "so what i want you to do".to_string()];
        let s = structure_text("Thinking aloud. So what I want you to do is ship it.", &markers).unwrap();
        assert_eq!(s.marker, "so what i want you to do");
        assert_eq!(s.context, "Thinking aloud.");
        // Without the leading "so", the shorter marker still matches on its own.
        let s = structure_text("Thinking aloud. What I want you to do is ship it.", &markers).unwrap();
        assert_eq!(s.marker, "what i want you to do");
        // And a later restatement still beats an earlier, longer statement.
        let s = structure_text(
            "So what I want you to do is A. Hmm. What I want you to do is B.",
            &markers,
        )
        .unwrap();
        assert!(s.request.contains("is B") && s.context.contains("is A"), "{s:?}");
    }

    #[test]
    fn splits_at_the_marker_keeping_it_in_the_request() {
        let t = "I was mulling over the cache design and maybe Redis is overkill. \
                 So what I want you to do is start with an in-memory map.";
        let s = structure_text(t, &markers()).expect("marker should match");
        assert!(s.context.starts_with("I was mulling"));
        assert!(!s.context.to_lowercase().contains("so what i want"));
        assert!(s.request.starts_with("So what I want you to do"));
        assert!(s.request.ends_with("in-memory map."));
        assert!(s.draft.contains("# Context"));
        assert!(s.draft.contains("# Request (authoritative)"));
    }

    #[test]
    fn matches_despite_punctuation_and_case() {
        let t = "Random rambling here. So, what I want you to do: fix the login bug.";
        let s = structure_text(t, &markers()).expect("normalized match");
        assert!(s.request.starts_with("So, what I want you to do"));
        assert_eq!(s.marker, "so what i want you to do");
    }

    #[test]
    fn last_marker_wins_when_restated() {
        let t = "So what I want you to do is A. Hmm, actually more thinking. \
                 So what I want you to do is B instead.";
        let s = structure_text(t, &markers()).unwrap();
        assert!(s.request.contains("B instead"));
        assert!(s.context.contains("is A"), "first statement becomes context");
    }

    #[test]
    fn no_marker_means_none() {
        assert!(structure_text("Just a plain thought with no keyword.", &markers()).is_none());
        assert!(structure_text("", &markers()).is_none());
    }

    #[test]
    fn marker_at_start_gives_plain_request_draft() {
        let t = "So what I want you to do is ship it.";
        let s = structure_text(t, &markers()).unwrap();
        assert!(s.context.is_empty());
        assert_eq!(s.draft, s.request, "no headers when there is no context");
    }
}
