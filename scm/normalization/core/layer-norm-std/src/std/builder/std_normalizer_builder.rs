use super::super::svc::StdNormalizerSvc;
use normalization_api::{BuilderError, Norm, NormalizerBuilder, NormalizerSvc};

pub(crate) struct StdNormalizerBuilder<N> {
    norm: N,
}

impl<N: Norm> From<N> for StdNormalizerBuilder<N> {
    fn from(norm: N) -> Self {
        Self { norm }
    }
}

impl<N: Norm> NormalizerBuilder for StdNormalizerBuilder<N> {
    type Norm = N;
    type WithNorm<T: Norm> = StdNormalizerBuilder<T>;

    fn with_norm<T: Norm>(self, norm: T) -> Self::WithNorm<T> {
        StdNormalizerBuilder { norm }
    }

    fn build(self) -> Result<impl NormalizerSvc, BuilderError> {
        Ok(StdNormalizerSvc::from(self.norm))
    }
}
