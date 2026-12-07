use activation_api::{Activation, ActivatorBuilder, BuilderError};

pub(crate) struct SpiActivatorBuilder<A> {
    activation: A,
}

impl<A: Activation> From<A> for SpiActivatorBuilder<A> {
    fn from(activation: A) -> Self {
        Self { activation }
    }
}

impl<A: Activation> ActivatorBuilder for SpiActivatorBuilder<A> {
    type Activation = A;
    type WithActivation<T: Activation> = SpiActivatorBuilder<T>;

    fn with_activation<T: Activation>(self, activation: T) -> Self::WithActivation<T> {
        SpiActivatorBuilder { activation }
    }

    fn build(self) -> Result<impl Activation, BuilderError> {
        Ok(self.activation)
    }
}
