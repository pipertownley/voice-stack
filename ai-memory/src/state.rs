use std::sync::Arc;

use crate::config::Settings;
use crate::store::StorageBackend;

#[derive(Clone)]
pub struct AppState {
    pub settings: Settings,
    pub storage: Arc<dyn StorageBackend>,
}

impl AppState {
    pub fn new(settings: Settings, storage: Arc<dyn StorageBackend>) -> Self {
        Self { settings, storage }
    }
}
