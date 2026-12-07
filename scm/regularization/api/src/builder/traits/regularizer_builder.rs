use crate::{BuilderError, Regularizer, RegularizerSvc};

/// Type-state builder contract for constructing a [`RegularizerSvc`].
///
/// ```compile_fail,E0277
/// use regularization_api::RegularizerBuilder;
/// struct NotAnImpl;
/// fn f<B: RegularizerBuilder>(b: B) { let _ = b.with_regularizer(NotAnImpl); }
/// ```
pub trait RegularizerBuilder: Sized {
    type Regularizer: Regularizer;
    type WithRegularizer<T: Regularizer>: RegularizerBuilder<Regularizer = T>;

    fn with_regularizer<T: Regularizer>(self, regularizer: T) -> Self::WithRegularizer<T>;
    fn build(self) -> Result<impl RegularizerSvc, BuilderError>;
}
