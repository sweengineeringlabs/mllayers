/// Growing O(L) KV-cache for standard multi-head / grouped-query attention.
pub struct StandardKvCache {
    pub(crate) keys: Vec<Vec<f32>>,
    pub(crate) vals: Vec<Vec<f32>>,
    pub(crate) dim: usize,
}

impl StandardKvCache {
    pub fn new(dim: usize) -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}
