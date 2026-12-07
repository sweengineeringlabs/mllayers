use normalization_api::{
    NormalizerBuilder, NormalizerSvc, Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse,
};
use layer_norm_std::StdNormalizerSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NormalizationServiceHandler;

impl NormalizationServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn normalize<P: Norm>(
        provider: P,
        req: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError> {
        let svc = StdNormalizerSvc::<()>::builder(provider).build()?;
        svc.normalize(req)
    }
}
