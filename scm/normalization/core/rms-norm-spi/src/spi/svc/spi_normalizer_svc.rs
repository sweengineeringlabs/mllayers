use super::super::builder::SpiNormalizerBuilder;
use super::super::spi_norm::SpiNorm;
use normalization_api::{Norm, NormalizerBuilder, NormalizerSvc};

/// BatchNorm1d SPI service entrypoint.
pub struct SpiNormalizerSvc<N = ()> {
    _norm: N,
    _default: SpiNorm,
}

impl<N> From<N> for SpiNormalizerSvc<N> {
    fn from(norm: N) -> Self {
        Self {
            _norm: norm,
            _default: SpiNorm::default(),
        }
    }
}

impl Default for SpiNormalizerSvc<()> {
    fn default() -> Self {
        Self {
            _norm: (),
            _default: SpiNorm::default(),
        }
    }
}

impl<N> NormalizerSvc for SpiNormalizerSvc<N> {
    fn builder<T: Norm>(norm: T) -> impl NormalizerBuilder<Norm = T> {
        SpiNormalizerBuilder::from(norm)
    }
}
