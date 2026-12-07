use attention_api::{
    AttenderBuilder, AttenderSvc, AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use full_gqa_std::StdAttenderSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionServiceHandler;

impl AttentionServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn step<P: AttentionBlock>(
        provider: P,
        req: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        let svc = StdAttenderSvc::<()>::builder(provider).build()?;
        svc.step(req)
    }
}
