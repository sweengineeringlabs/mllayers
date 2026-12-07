use crate::{BuilderError, Projection, ProjectorSvc};

/// Type-state builder contract for constructing a [`ProjectorSvc`].
///
/// ```compile_fail,E0277
/// use projection_api::ProjectorBuilder;
/// struct NotAnImpl;
/// fn f<B: ProjectorBuilder>(b: B) { let _ = b.with_projection(NotAnImpl); }
/// ```
pub trait ProjectorBuilder: Sized {
    type Projection: Projection;
    type WithProjection<T: Projection>: ProjectorBuilder<Projection = T>;

    fn with_projection<T: Projection>(self, projection: T) -> Self::WithProjection<T>;
    fn build(self) -> Result<impl ProjectorSvc, BuilderError>;
}
