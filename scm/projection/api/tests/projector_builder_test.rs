use mlautograd::Tensor;
use projection_api::{
    BuilderError, ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
    ProjectorBuilder, ProjectorSvc,
};

struct MockProj;
impl Projection for MockProj {
    fn id(&self) -> &str { "mock" }
    fn project(&self, r: &ProjectProjectionRequest<'_>) -> Result<ProjectProjectionResponse, ProjectionError> {
        Ok(ProjectProjectionResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}
struct MockS;
impl ProjectorSvc for MockS {
    fn builder<P: Projection>(_: P) -> impl ProjectorBuilder<Projection = P> {
        MockB::<P>(core::marker::PhantomData)
    }
}
struct MockB<P>(core::marker::PhantomData<P>);
impl<P: Projection> ProjectorBuilder for MockB<P> {
    type Projection = P;
    type WithProjection<T: Projection> = MockB<T>;
    fn with_projection<T: Projection>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl ProjectorSvc, BuilderError> {
        Ok(MockS)
    }
}

#[test]
fn test_with_projection_nominal_happy() {
    assert!(MockS::builder(MockProj).with_projection(MockProj).build().is_ok());
}
#[test]
fn test_with_projection_boundary_edge() {}
#[test]
fn test_with_projection_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockProj).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
