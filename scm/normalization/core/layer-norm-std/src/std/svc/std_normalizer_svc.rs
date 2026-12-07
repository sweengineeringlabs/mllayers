use super::super::builder::StdNormalizerBuilder;
use super::super::std_norm::StdNorm;
use mlautograd::Tensor;
use normalization_api::{
    Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse, NormalizerBuilder,
    NormalizerSvc,
};

/// Standard LayerNorm service entrypoint.
pub struct StdNormalizerSvc<N = ()> {
    _norm: N,
    _default: StdNorm,
}

impl<N> From<N> for StdNormalizerSvc<N> {
    fn from(norm: N) -> Self {
        Self {
            _norm: norm,
            _default: StdNorm::default(),
        }
    }
}

impl Default for StdNormalizerSvc<()> {
    fn default() -> Self {
        Self {
            _norm: (),
            _default: StdNorm::default(),
        }
    }
}

impl<N> NormalizerSvc for StdNormalizerSvc<N> {
    fn builder<T: Norm>(norm: T) -> impl NormalizerBuilder<Norm = T> {
        StdNormalizerBuilder::from(norm)
    }
}

impl Norm for StdNormalizerSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn normalize(
        &self,
        request: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError> {
        self._default.normalize(request)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self._default.parameters()
    }
}
