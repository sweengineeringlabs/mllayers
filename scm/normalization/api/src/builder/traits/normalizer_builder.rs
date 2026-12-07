use crate::{BuilderError, Norm, NormalizerSvc};

/// Type-state builder contract for constructing a [`NormalizerSvc`].
///
/// ```compile_fail,E0277
/// use normalization_api::NormalizerBuilder;
/// struct NotAnImpl;
/// fn f<B: NormalizerBuilder>(b: B) { let _ = b.with_norm(NotAnImpl); }
/// ```
pub trait NormalizerBuilder: Sized {
    type Norm: Norm;
    type WithNorm<T: Norm>: NormalizerBuilder<Norm = T>;

    fn with_norm<T: Norm>(self, norm: T) -> Self::WithNorm<T>;
    fn build(self) -> Result<impl NormalizerSvc, BuilderError>;
}
