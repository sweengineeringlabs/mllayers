use regularization_api::{
    RegularizerBuilder, RegularizerSvc, Regularizer, RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse,
};
use dropout_std::StdRegularizerSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegularizationServiceHandler;

impl RegularizationServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn regularize<P: Regularizer>(
        provider: P,
        req: &RegularizeRegularizerRequest<'_>,
    ) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        let svc = StdRegularizerSvc::<()>::builder(provider).build()?;
        svc.regularize(req)
    }
}
