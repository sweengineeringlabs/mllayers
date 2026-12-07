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
fn test_builder_nominal_happy() {
    assert!(<SpiProjectorSvc as ProjectorSvc>::builder(MockProj).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = SpiProjectorSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <SpiProjectorSvc as ProjectorSvc>::builder::<MockProj>;
}
