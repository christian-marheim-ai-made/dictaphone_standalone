//! The recording/job lifecycle (PLAN §7). Persisted to `meta.json` so a restart recovers state.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Capture in progress (transient; not usually persisted).
    Recording,
    /// Audio captured and written to disk.
    Recorded,
    /// Validating + measuring quality of the canonical audio.
    Normalizing,
    /// Recognition running.
    Transcribing,
    /// Deriving confidence/silence signals and review flags.
    PostProcessing,
    /// Transcript ready; awaiting the user's review + approval.
    ReadyForReview,
    /// User approved and text was handed off.
    Approved,
    /// Something went wrong (see `failure_reason`); retryable.
    Failed,
    /// User discarded the recording.
    Discarded,
}

impl JobState {
    /// The next state on a successful pipeline step, following the happy path.
    pub fn next_on_success(self) -> Option<JobState> {
        use JobState::*;
        match self {
            Recorded => Some(Normalizing),
            Normalizing => Some(Transcribing),
            Transcribing => Some(PostProcessing),
            PostProcessing => Some(ReadyForReview),
            _ => None,
        }
    }

    /// Whether a transition is part of the defined lifecycle. Failure/discard can happen from any
    /// non-terminal state; review can loop (re-approve after further edits).
    pub fn can_transition(self, to: JobState) -> bool {
        use JobState::*;
        if matches!(to, Failed | Discarded) {
            return !self.is_terminal();
        }
        match (self, to) {
            (Recording, Recorded) => true,
            (Recorded, Normalizing) => true,
            (Normalizing, Transcribing) => true,
            (Transcribing, PostProcessing) => true,
            (PostProcessing, ReadyForReview) => true,
            (ReadyForReview, Approved) => true,
            (Approved, ReadyForReview) => true, // edit again after approving
            // retry a failed job from the top
            (Failed, Normalizing) => true,
            _ => false,
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, JobState::Discarded)
    }
}

#[cfg(test)]
mod tests {
    use super::JobState::*;

    #[test]
    fn happy_path_advances() {
        assert_eq!(Recorded.next_on_success(), Some(Normalizing));
        assert_eq!(Normalizing.next_on_success(), Some(Transcribing));
        assert_eq!(Transcribing.next_on_success(), Some(PostProcessing));
        assert_eq!(PostProcessing.next_on_success(), Some(ReadyForReview));
        assert_eq!(ReadyForReview.next_on_success(), None);
    }

    #[test]
    fn legal_and_illegal_transitions() {
        assert!(ReadyForReview.can_transition(Approved));
        assert!(Approved.can_transition(ReadyForReview)); // edit again
        assert!(Failed.can_transition(Normalizing)); // retry
        assert!(!Recorded.can_transition(Approved)); // can't skip the pipeline
        assert!(!ReadyForReview.can_transition(Transcribing));
    }

    #[test]
    fn failure_and_discard_from_any_live_state() {
        assert!(Transcribing.can_transition(Failed));
        assert!(Recorded.can_transition(Discarded));
        // discarded is terminal
        assert!(!Discarded.can_transition(Failed));
        assert!(Discarded.is_terminal());
    }
}
