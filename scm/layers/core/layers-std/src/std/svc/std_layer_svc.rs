use super::super::attention::{FullGqaAttention, GatedDeltaNet, StdAttentionBlock};
use super::super::builder::StdLayerBuilder;
use super::super::embedding::{StdEmbedding, TokenEmbedding};
use super::super::layer_local::{
    BatchNorm1dLocal, BatchNorm1dState, Conv1dLocal, DropoutLocal, LayerNormLocal, LinearLocal,
    LoraLinearLocal,
};
use super::super::memory::{HashEngramStore, StdMemoryStore};
use super::super::state_cache::{
    RecurrentFixedState, StandardKvCache, StandardKvCacheState, StdKvCacheStrategy,
};
use super::super::std_layer::StdLayer;
use mlautograd::Tensor;
use mllayer_api::{Layer, LayerBuilder, LayerSvc};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

/// Composed pure-Rust layer pipeline assembled via [`StdLayerBuilder`].
pub struct StdLayerSvc<A, E, K, L, M, V> {
    _attention: Option<A>,
    _embedding: Option<E>,
    _cache: Option<K>,
    _layer: Option<L>,
    _memory: Option<M>,
    _validator: Option<V>,
}

impl<A, E, K, L, M, V> StdLayerSvc<A, E, K, L, M, V> {
    fn from_parts(
        attention: Option<A>,
        embedding: Option<E>,
        cache: Option<K>,
        layer: Option<L>,
        memory: Option<M>,
        validator: Option<V>,
    ) -> Self {
        Self {
            _attention: attention,
            _embedding: embedding,
            _cache: cache,
            _layer: layer,
            _memory: memory,
            _validator: validator,
        }
    }
}

impl<A, E, K, L, M, V> LayerSvc for StdLayerSvc<A, E, K, L, M, V> {
    fn builder<T: Layer>(layer: T) -> impl LayerBuilder<Layer = T> {
        StdLayerBuilder::<(), (), (), T, (), ()>::from(layer)
    }
}

impl<A, E, K, L, M, V> From<(Option<A>, Option<E>, Option<K>, Option<L>, Option<M>, Option<V>)>
    for StdLayerSvc<A, E, K, L, M, V>
{
    fn from(parts: (Option<A>, Option<E>, Option<K>, Option<L>, Option<M>, Option<V>)) -> Self {
        Self::from_parts(parts.0, parts.1, parts.2, parts.3, parts.4, parts.5)
    }
}

impl From<&str>
    for StdLayerSvc<StdAttentionBlock, StdEmbedding, StdKvCacheStrategy, StdLayer, StdMemoryStore, ()>
{
    fn from(preset: &str) -> Self {
        let lin = || LinearLocal {
            weight: Tensor::randn([4, 4]),
            bias: Tensor::zeros([4]),
        };
        let std_cache = || {
            StdKvCacheStrategy::Standard(StandardKvCache {
                state: Mutex::new(StandardKvCacheState {
                    keys: Vec::new(),
                    vals: Vec::new(),
                }),
                dim: 4,
            })
        };
        let rec_cache = || {
            StdKvCacheStrategy::Recurrent(RecurrentFixedState {
                state: Mutex::new(vec![0.0; 16]),
                dim: 4,
                decay: 0.995,
            })
        };
        let (attention, cache, memory) = match preset {
            "full-gqa" => (
                StdAttentionBlock::FullGqa(FullGqaAttention {
                    q_proj: lin(),
                    k_proj: lin(),
                    v_proj: lin(),
                    o_proj: lin(),
                    cache: std_cache(),
                }),
                std_cache(),
                StdMemoryStore::None,
            ),
            _ => (
                StdAttentionBlock::GatedDeltaNet(GatedDeltaNet {
                    q_proj: lin(),
                    k_proj: lin(),
                    v_proj: lin(),
                    gate_proj: lin(),
                    o_proj: lin(),
                    cache: rec_cache(),
                }),
                rec_cache(),
                StdMemoryStore::HashEngram(HashEngramStore {
                    table: Mutex::new(HashMap::new()),
                    dim: 4,
                }),
            ),
        };
        let layer = StdLayer::Sequential(vec![
            StdLayer::Linear(lin()),
            StdLayer::Conv1d(Conv1dLocal {
                weight: Tensor::randn([2, 3, 3]),
                bias: Tensor::zeros([2]),
                in_channels: 3,
                out_channels: 2,
                kernel_size: 3,
                stride: 1,
                padding: 0,
                dilation: 1,
            }),
            StdLayer::LoraLinear(LoraLinearLocal {
                base_weight: Tensor::randn([4, 4]),
                base_bias: Some(Tensor::zeros([4])),
                lora_a: Tensor::randn([4, 2]),
                lora_b: Tensor::zeros([2, 4]),
                scale: 1.0,
                dropout: None,
                training: AtomicBool::new(true),
            }),
            StdLayer::LayerNorm(LayerNormLocal {
                gamma: Tensor::ones([4]),
                beta: Tensor::zeros([4]),
                normalized_shape: vec![4],
                eps: 1e-5,
            }),
            StdLayer::BatchNorm1d(BatchNorm1dLocal {
                gamma: Tensor::ones([4]),
                beta: Tensor::zeros([4]),
                state: Mutex::new(BatchNorm1dState {
                    running_mean: vec![0.0; 4],
                    running_var: vec![1.0; 4],
                    training: true,
                }),
                num_features: 4,
                eps: 1e-5,
                momentum: 0.1,
            }),
            StdLayer::Dropout(DropoutLocal {
                p: 0.1,
                training: AtomicBool::new(false),
            }),
            StdLayer::Relu,
            StdLayer::Gelu,
            StdLayer::Silu,
            StdLayer::Sigmoid,
            StdLayer::Tanh,
        ]);
        let embedding = StdEmbedding(TokenEmbedding {
            id: "token".to_owned(),
            vocab_size: 16,
            d_model: 4,
            weight: Tensor::randn([16, 4]),
        });
        Self::from_parts(
            Some(attention),
            Some(embedding),
            Some(cache),
            Some(layer),
            Some(memory),
            None,
        )
    }
}
