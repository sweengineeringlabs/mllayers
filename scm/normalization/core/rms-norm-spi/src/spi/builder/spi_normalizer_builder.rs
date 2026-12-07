use normalization_api::{BuilderError, Norm, NormalizerBuilder};

pub(crate) struct SpiNormalizerBuilder<N> {
    norm: N,
}

impl<N: Norm> From<N> for SpiNormalizerBuilder<N> {
    fn from(norm: N) -> Self {
        Self { norm }
    }
}

impl<N: Norm> NormalizerBuilder for SpiNormalizerBuilder<N> {
    type Norm = N;
    type WithNorm<T: Norm> = SpiNormalizerBuilder<T>;

    fn with_norm<T: Norm>(self, norm: T) -> Self::WithNorm<T> {
        SpiNormalizerBuilder { norm }
    }

    fn build(self) -> Result<impl Norm, BuilderError> {
        Ok(self.norm)
    }
}
