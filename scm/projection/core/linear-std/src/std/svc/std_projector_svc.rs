use super::super::builder::StdProjectorBuilder;
use super::super::std_projection::StdProjection;
use projection_api::{Projection, ProjectorBuilder, ProjectorSvc};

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
