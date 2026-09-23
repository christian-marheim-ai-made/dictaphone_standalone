//! The engine registry (PLAN-NORWEGIAN-INTEGRATION S2): every configured model by id, which model
//! serves each language, and the engine a transcription goes through.
//!
//! A recording in Norwegian is transcribed by the Norwegian model and one in English by the English
//! model — the owner's EN/NO/NN toggle picks the model, not just the language code. Every other
//! model stays reachable by id for **compare** (read-only alternates of the same audio).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;

use super::fake::FakeTranscriber;
use super::whisper_cli::WhisperCliTranscriber;
use super::Transcriber;
use crate::config::{Config, EngineConfig};
use crate::transcript::lang::Lang;

/// One model the registry can run.
pub struct RegisteredModel {
    pub id: String,
    /// The GGML file (`None` for the fake engine).
    pub path: Option<PathBuf>,
    pub engine: Arc<dyn Transcriber>,
}

/// What the page and API show about a model.
#[derive(Clone, Debug, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub path: Option<String>,
    /// Languages this model is the default for.
    pub default_for: Vec<Lang>,
    /// How it runs: `fake`, `cli` (one process per transcription) or `resident`.
    pub kind: String,
}

pub struct Engines {
    models: Vec<RegisteredModel>,
    /// Language → index into `models`; a language missing here uses model 0.
    model_for: BTreeMap<Lang, usize>,
}

impl Engines {
    /// Build the registry `config` describes (the fake engine when no model is installed).
    pub fn from_config(config: &Config) -> Engines {
        match &config.engine {
            EngineConfig::Fake => match std::env::var("DICTAPHONE_FAKE_MODELS") {
                // Development only (the page's compare tab without real models): several fake
                // "models" by id, mapped to languages with the usual DICTAPHONE_MODEL_EN/_NO/_NN.
                Ok(list) if !list.trim().is_empty() => {
                    let models: Vec<RegisteredModel> = list
                        .split(',')
                        .map(crate::config::sanitize_id)
                        .map(|id| RegisteredModel {
                            engine: Arc::new(FakeTranscriber::named(&id)) as Arc<dyn Transcriber>,
                            id,
                            path: None,
                        })
                        .collect();
                    let model_for = [(Lang::En, "DICTAPHONE_MODEL_EN"), (Lang::No, "DICTAPHONE_MODEL_NO"), (Lang::Nn, "DICTAPHONE_MODEL_NN")]
                        .into_iter()
                        .filter_map(|(l, key)| std::env::var(key).ok().map(|id| (l, crate::config::sanitize_id(&id))))
                        .collect();
                    tracing::warn!(models = %list, "engine: FAKE models for development (DICTAPHONE_FAKE_MODELS)");
                    Engines::with_models(models, &model_for)
                }
                _ => Engines::single("fake", None, Arc::new(FakeTranscriber::default())),
            },
            EngineConfig::Whisper(w) => {
                let models = w
                    .models
                    .iter()
                    .map(|m| RegisteredModel {
                        id: m.id.clone(),
                        path: Some(m.path.clone()),
                        engine: Arc::new(WhisperCliTranscriber::new(w.cli_for(m))) as Arc<dyn Transcriber>,
                    })
                    .collect();
                Engines::with_models(models, &w.model_for)
            }
        }
    }

    /// One model serving every language.
    pub fn single(id: &str, path: Option<PathBuf>, engine: Arc<dyn Transcriber>) -> Engines {
        Engines::with_models(vec![RegisteredModel { id: id.to_string(), path, engine }], &BTreeMap::new())
    }

    /// Explicit models plus a language → model-id map (unknown ids fall back to the first model).
    ///
    /// # Panics
    /// If `models` is empty — a registry always has at least one engine.
    pub fn with_models(models: Vec<RegisteredModel>, model_for: &BTreeMap<Lang, String>) -> Engines {
        assert!(!models.is_empty(), "an engine registry needs at least one model");
        let index = model_for
            .iter()
            .filter_map(|(lang, id)| models.iter().position(|m| &m.id == id).map(|i| (*lang, i)))
            .collect();
        Engines { models, model_for: index }
    }

    /// The model that transcribes recordings in `lang`.
    pub fn for_language(&self, lang: Lang) -> &RegisteredModel {
        &self.models[self.model_for.get(&lang).copied().unwrap_or(0)]
    }

    pub fn get(&self, id: &str) -> Option<&RegisteredModel> {
        self.models.iter().find(|m| m.id == id)
    }

    pub fn ids(&self) -> Vec<String> {
        self.models.iter().map(|m| m.id.clone()).collect()
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn status(&self) -> Vec<ModelStatus> {
        self.models
            .iter()
            .map(|m| ModelStatus {
                id: m.id.clone(),
                path: m.path.as_ref().map(|p| p.display().to_string()),
                default_for: Lang::ALL.into_iter().filter(|l| self.for_language(*l).id == m.id).collect(),
                kind: if m.path.is_none() { "fake".into() } else { "cli".into() },
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake(id: &str) -> RegisteredModel {
        RegisteredModel { id: id.into(), path: None, engine: Arc::new(FakeTranscriber::named(id)) }
    }

    #[test]
    fn each_language_gets_its_model_and_the_rest_fall_back_to_the_first() {
        let e = Engines::with_models(
            vec![fake("large-v3"), fake("nb-large"), fake("nb-medium")],
            &BTreeMap::from([(Lang::No, "nb-large".to_string()), (Lang::Nn, "nb-large".to_string())]),
        );
        assert_eq!(e.for_language(Lang::En).id, "large-v3");
        assert_eq!(e.for_language(Lang::No).id, "nb-large");
        assert_eq!(e.for_language(Lang::Nn).id, "nb-large");
        assert!(e.get("nb-medium").is_some(), "a comparison model stays reachable by id");
        let s = e.status();
        assert_eq!(s[1].default_for, vec![Lang::No, Lang::Nn]);
        assert!(s[2].default_for.is_empty());
    }
}
