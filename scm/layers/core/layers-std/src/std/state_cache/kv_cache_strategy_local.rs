use std::sync::Mutex;

pub(crate) struct StandardKvCacheState {
    pub(crate) keys: Vec<Vec<f32>>,
    pub(crate) vals: Vec<Vec<f32>>,
}

pub(crate) struct StandardKvCache {
    pub(crate) state: Mutex<StandardKvCacheState>,
    pub(crate) dim: usize,
}

pub(crate) struct RecurrentFixedState {
    pub(crate) state: Mutex<Vec<f32>>,
    pub(crate) dim: usize,
    pub(crate) decay: f32,
}
