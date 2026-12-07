use super::super::svc::StdProjectorSvc;
use projection_api::{BuilderError, Projection, ProjectorBuilder, ProjectorSvc};

pub(crate) struct StdProjectorBuilder<P> {
    projection: P,
}

impl<P: Projection> From<P> for StdProjectorBuilder<P> {
    fn from(projection: P) -> Self {
        Self { projection }
    }
}

impl<P: Projection> ProjectorBuilder for StdProjectorBuilder<P> {
    type Projection = P;
    type WithProjection<T: Projection> = StdProjectorBuilder<T>;

    fn with_projection<T: Projection>(self, projection: T) -> Self::WithProjection<T> {
        StdProjectorBuilder { projection }
    }

    fn build(self) -> Result<impl ProjectorSvc, BuilderError> {
        Ok(StdProjectorSvc::from(self.projection))
    }
}
