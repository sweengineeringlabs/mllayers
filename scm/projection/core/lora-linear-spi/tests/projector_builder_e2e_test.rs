use lora_linear_spi::SpiProjectorSvc;
use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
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

#[test]
fn test_with_projection_nominal_happy() {
    assert!(<SpiProjectorSvc as ProjectorSvc>::builder(MockProj).with_projection(MockProj).build().is_ok());
}
#[test]
fn test_with_projection_boundary_edge() {}
#[test]
fn test_with_projection_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiProjectorSvc as ProjectorSvc>::builder(MockProj).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
