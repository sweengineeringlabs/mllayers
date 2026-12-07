use projection_api::{BuilderError, Projection, ProjectorBuilder};

pub(crate) struct SpiProjectorBuilder<P> {
    projection: P,
}

impl<P: Projection> From<P> for SpiProjectorBuilder<P> {
    fn from(projection: P) -> Self {
        Self { projection }
    }
}

impl<P: Projection> ProjectorBuilder for SpiProjectorBuilder<P> {
    type Projection = P;
    type WithProjection<T: Projection> = SpiProjectorBuilder<T>;

    fn with_projection<T: Projection>(self, projection: T) -> Self::WithProjection<T> {
        SpiProjectorBuilder { projection }
    }

    fn build(self) -> Result<impl Projection, BuilderError> {
        Ok(self.projection)
    }
}
