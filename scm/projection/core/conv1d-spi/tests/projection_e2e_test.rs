use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

struct E2eProj;
impl Projection for E2eProj {
    fn id(&self) -> &str { "e2e_linear" }
    fn project(&self, r: &ProjectProjectionRequest<'_>) -> Result<ProjectProjectionResponse, ProjectionError> {
        if r.input().numel() == 0 {
            return Err(ProjectionError::InvalidConfig("empty".to_owned()));
        }
        Ok(ProjectProjectionResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_project_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eProj.project(&ProjectProjectionRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_project_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eProj.project(&ProjectProjectionRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_project_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eProj.project(&ProjectProjectionRequest::new(&x)).is_err());
}
