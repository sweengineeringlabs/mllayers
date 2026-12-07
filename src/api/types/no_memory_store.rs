/// Baseline no-op external memory store (all recall must come from `KvCacheStrategy`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoMemoryStore;

impl NoMemoryStore {
    pub fn new() -> Self {
        Self
    }
}
