use mllayer_api::{
    LayerBuilder, LayerSvc, Layer, LayerError, ForwardLayerRequest, ForwardLayerResponse,
};
use mllayer_std::StdLayerSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayersServiceHandler;

impl LayersServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn forward<P: Layer>(
        provider: P,
        req: &ForwardLayerRequest<'_>,
    ) -> Result<ForwardLayerResponse, LayerError> {
        let svc = StdLayerSvc::<()>::builder(provider).build()?;
        svc.forward(req)
    }
}
