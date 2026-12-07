use projection_api::{
    ProjectorBuilder, ProjectorSvc, Projection, ProjectionError, ProjectProjectionRequest, ProjectProjectionResponse,
};
use linear_std::StdProjectorSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectionServiceHandler;

impl ProjectionServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn project<P: Projection>(
        provider: P,
        req: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        let svc = StdProjectorSvc::<()>::builder(provider).build()?;
        svc.project(req)
    }
}
