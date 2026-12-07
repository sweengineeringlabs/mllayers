use super::super::builder::SpiActivatorBuilder;
use super::super::spi_activation::SpiActivation;
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
    ActivatorBuilder, ActivatorSvc,
};

/// Sigmoid activation SPI service entrypoint.
pub struct SpiActivatorSvc<A = ()> {
    _activation: A,
    _default: SpiActivation,
}

impl<A> From<A> for SpiActivatorSvc<A> {
    fn from(activation: A) -> Self {
        Self {
            _activation: activation,
            _default: SpiActivation,
        }
    }
}

impl Default for SpiActivatorSvc<()> {
    fn default() -> Self {
        Self {
            _activation: (),
            _default: SpiActivation,
        }
    }
}

impl<A> ActivatorSvc for SpiActivatorSvc<A> {
    fn builder<T: Activation>(activation: T) -> impl ActivatorBuilder<Activation = T> {
        SpiActivatorBuilder::from(activation)
    }
}

impl Activation for SpiActivatorSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        self._default.activate(request)
    }
}
