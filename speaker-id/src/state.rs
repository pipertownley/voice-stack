use std::sync::{Arc, Mutex};

use crate::config::Settings;
use crate::model::SpeakerModel;

#[derive(Clone)]
pub struct AppState {
    pub settings: Settings,
    pub model: Arc<Mutex<SpeakerModel>>,
}

impl AppState {
    pub fn new(settings: Settings, model: SpeakerModel) -> Self {
        Self {
            settings,
            model: Arc::new(Mutex::new(model)),
        }
    }
}
