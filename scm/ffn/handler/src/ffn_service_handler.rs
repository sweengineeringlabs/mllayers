use ffn_api::{
    FeedForwarderBuilder, FeedForwarderSvc, FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse,
};
use swiglu_std::StdFeedForwarderSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FfnServiceHandler;

impl FfnServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn forward<P: FfnBlock>(
        provider: P,
        req: &ForwardFfnBlockRequest<'_>,
    ) -> Result<ForwardFfnBlockResponse, FfnError> {
        let svc = StdFeedForwarderSvc::<()>::builder(provider).build()?;
        svc.forward(req)
    }
}
