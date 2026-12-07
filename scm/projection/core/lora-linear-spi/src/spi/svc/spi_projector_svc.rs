use super::super::builder::SpiProjectorBuilder;
use super::super::spi_projection::SpiProjection;
use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
    ProjectorBuilder, ProjectorSvc,
};

/// LoRA Linear SPI projection service entrypoint.
pub struct SpiProjectorSvc<P = ()> {
    _projection: P,
    _default: SpiProjection,
}

impl<P> From<P> for SpiProjectorSvc<P> {
    fn from(projection: P) -> Self {
        Self {
            _projection: projection,
            _default: SpiProjection::default(),
        }
    }
}

impl Default for SpiProjectorSvc<()> {
    fn default() -> Self {
        Self {
            _projection: (),
            _default: SpiProjection::default(),
        }
    }
}

impl<P> ProjectorSvc for SpiProjectorSvc<P> {
    fn builder<T: Projection>(projection: T) -> impl ProjectorBuilder<Projection = T> {
        SpiProjectorBuilder::from(projection)
    }
}

impl Projection for SpiProjectorSvc<()> {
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
