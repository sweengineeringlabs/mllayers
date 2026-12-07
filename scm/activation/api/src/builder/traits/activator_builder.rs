use super::super::error::BuilderError;
use crate::{Activation, ActivatorSvc};

/// Type-state builder contract for constructing an [`ActivatorSvc`].
///
/// ```compile_fail,E0277
/// use activation_api::ActivatorBuilder;
/// struct NotAnImpl;
/// fn f<B: ActivatorBuilder>(b: B) { let _ = b.with_activation(NotAnImpl); }
/// ```
pub trait ActivatorBuilder: Sized {
    type Activation: Activation;
    type WithActivation<T: Activation>: ActivatorBuilder<Activation = T>;

    fn with_activation<T: Activation>(self, activation: T) -> Self::WithActivation<T>;
    fn build(self) -> Result<impl ActivatorSvc, BuilderError>;
}
