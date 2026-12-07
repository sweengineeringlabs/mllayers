use super::super::builder::StdProjectorBuilder;
use super::super::std_projection::StdProjection;
use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
    ProjectorBuilder, ProjectorSvc,
};

/// Standard Linear projection service entrypoint.
pub struct StdProjectorSvc<P = ()> {
    _projection: P,
    _default: StdProjection,
}

impl<P> From<P> for StdProjectorSvc<P> {
    fn from(projection: P) -> Self {
        Self {
            _projection: projection,
            _default: StdProjection::default(),
        }
    }
}

impl Default for StdProjectorSvc<()> {
    fn default() -> Self {
        Self {
            _projection: (),
            _default: StdProjection::default(),
        }
    }
}

impl<P> ProjectorSvc for StdProjectorSvc<P> {
    fn builder<T: Projection>(projection: T) -> impl ProjectorBuilder<Projection = T> {
        StdProjectorBuilder::from(projection)
    }
}

impl Projection for StdProjectorSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        self._default.project(request)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self._default.parameters()
    }
}
