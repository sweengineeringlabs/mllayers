use super::super::svc::StdActivatorSvc;
use activation_api::{Activation, ActivatorBuilder, ActivatorSvc, BuilderError};

pub(crate) struct StdActivatorBuilder<A> {
    activation: A,
}

impl<A: Activation> From<A> for StdActivatorBuilder<A> {
    fn from(activation: A) -> Self {
        Self { activation }
    }
}

impl<A: Activation> ActivatorBuilder for StdActivatorBuilder<A> {
    type Activation = A;
    type WithActivation<T: Activation> = StdActivatorBuilder<T>;

    fn with_activation<T: Activation>(self, activation: T) -> Self::WithActivation<T> {
        StdActivatorBuilder { activation }
    }

    fn build(self) -> Result<impl ActivatorSvc, BuilderError> {
        Ok(StdActivatorSvc::from(self.activation))
    }
}
