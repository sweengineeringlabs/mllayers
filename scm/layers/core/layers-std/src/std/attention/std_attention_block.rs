use super::attention_block_local::{FullGqaAttention, GatedDeltaNet};
use mllayer_api::attention::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};

/// Standard pure-Rust swappable attention block implementations.
pub(crate) enum StdAttentionBlock {
    FullGqa(FullGqaAttention),
    GatedDeltaNet(GatedDeltaNet),
}

impl AttentionBlock for StdAttentionBlock {
    fn id(&self) -> &str {
        match self {
            Self::FullGqa(_) => "full_gqa",
            Self::GatedDeltaNet(_) => "gated_deltanet",
        }
    }

    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        let out = match self {
            Self::FullGqa(a) => a.step(request.input())?,
            Self::GatedDeltaNet(a) => a.step(request.input())?,
        };
        Ok(StepAttentionBlockResponse::new(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::layer_local::LinearLocal;
    use super::super::super::state_cache::{
        RecurrentFixedState, StandardKvCache, StandardKvCacheState, StdKvCacheStrategy,
    };
    use mlautograd::Tensor;
    use std::sync::Mutex;

    fn linear(in_f: usize, out_f: usize) -> LinearLocal {
        let mut weight = Tensor::randn([out_f, in_f]);
        weight.set_requires_grad(true);
        let mut bias = Tensor::zeros([out_f]);
        bias.set_requires_grad(true);
        LinearLocal { weight, bias }
    }

    #[test]
    fn test_full_gqa_step_happy() {
        let attn = StdAttentionBlock::FullGqa(FullGqaAttention {
            q_proj: linear(4, 4),
            k_proj: linear(4, 4),
            v_proj: linear(4, 4),
            o_proj: linear(4, 4),
            cache: StdKvCacheStrategy::Standard(StandardKvCache {
                state: Mutex::new(StandardKvCacheState {
                    keys: Vec::new(),
                    vals: Vec::new(),
                }),
                dim: 4,
            }),
        });
        assert_eq!(attn.id(), "full_gqa");
        let x = Tensor::randn([1, 4]);
        let resp = attn.step(&StepAttentionBlockRequest::new(&x)).expect("step");
        assert_eq!(resp.output().shape(), &[1, 4]);
    }

    #[test]
    fn test_gated_deltanet_step_happy() {
        let attn = StdAttentionBlock::GatedDeltaNet(GatedDeltaNet {
            q_proj: linear(4, 4),
            k_proj: linear(4, 4),
            v_proj: linear(4, 4),
            gate_proj: linear(4, 4),
            o_proj: linear(4, 4),
            cache: StdKvCacheStrategy::Recurrent(RecurrentFixedState {
                state: Mutex::new(vec![0.0; 16]),
                dim: 4,
                decay: 0.995,
            }),
        });
        assert_eq!(attn.id(), "gated_deltanet");
        let x = Tensor::randn([1, 4]);
        let resp = attn.step(&StepAttentionBlockRequest::new(&x)).expect("step");
        assert_eq!(resp.output().shape(), &[1, 4]);
    }
}
