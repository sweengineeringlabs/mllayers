use super::super::builder::StdActivatorBuilder;
use super::super::std_activation::StdActivation;
use activation_api::{Activation, ActivatorBuilder, ActivatorSvc};

/// Standard SiLU activation service entrypoint.
pub struct StdActivatorSvc<A = ()> {
    _activation: A,
    _default: StdActivation,
}

impl<A> From<A> for StdActivatorSvc<A> {
    fn from(activation: A) -> Self {
        Self {
            _activation: activation,
            _default: StdActivation,
        }
    }
}

impl Default for StdActivatorSvc<()> {
    fn default() -> Self {
        Self {
            _activation: (),
            _default: StdActivation,
        }
    }
}

impl<A> ActivatorSvc for StdActivatorSvc<A> {
    fn builder<T: Activation>(activation: T) -> impl ActivatorBuilder<Activation = T> {
        StdActivatorBuilder::from(activation)
    }
}
