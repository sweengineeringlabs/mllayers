use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

struct MockProj;
impl Projection for MockProj {
    fn id(&self) -> &str { "mock_proj" }
    fn project(&self, r: &ProjectProjectionRequest<'_>) -> Result<ProjectProjectionResponse, ProjectionError> {
        Ok(ProjectProjectionResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockProj.id(), "mock_proj"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_project_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockProj.project(&ProjectProjectionRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_project_boundary_edge() {}
#[test]
fn test_project_invalid_error() {}
#[test]
fn test_parameters_nominal_happy() { assert!(MockProj.parameters().is_empty()); }
#[test]
fn test_parameters_boundary_edge() {}
#[test]
fn test_parameters_invalid_error() {}
