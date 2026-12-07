use mlautograd::Tensor;

/// Request DTO for [`crate::Projection::project`].
///
/// ```compile_fail,E0451
/// use projection_api::ProjectProjectionRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectProjectionRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ProjectProjectionRequest<'a> {
    input: &'a Tensor,
}

impl<'a> ProjectProjectionRequest<'a> {
    /// Creates a new projection request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
