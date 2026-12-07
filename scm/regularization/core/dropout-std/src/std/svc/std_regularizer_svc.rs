use super::super::builder::StdRegularizerBuilder;
use super::super::std_regularizer::StdRegularizer;
use regularization_api::{Regularizer, RegularizerBuilder, RegularizerSvc};

/// Standard Dropout regularization service entrypoint.
pub struct StdRegularizerSvc<R = ()> {
    _regularizer: R,
    _default: StdRegularizer,
}

impl<R> From<R> for StdRegularizerSvc<R> {
    fn from(regularizer: R) -> Self {
        Self {
            _regularizer: regularizer,
            _default: StdRegularizer::default(),
        }
    }
}

impl Default for StdRegularizerSvc<()> {
    fn default() -> Self {
        Self {
            _regularizer: (),
            _default: StdRegularizer::default(),
        }
    }
}

impl<R> RegularizerSvc for StdRegularizerSvc<R> {
    fn builder<T: Regularizer>(regularizer: T) -> impl RegularizerBuilder<Regularizer = T> {
        StdRegularizerBuilder::from(regularizer)
    }
}
