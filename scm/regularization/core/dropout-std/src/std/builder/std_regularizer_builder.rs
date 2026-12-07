use regularization_api::{BuilderError, Regularizer, RegularizerBuilder};

pub(crate) struct StdRegularizerBuilder<R> {
    regularizer: R,
}

impl<R: Regularizer> From<R> for StdRegularizerBuilder<R> {
    fn from(regularizer: R) -> Self {
        Self { regularizer }
    }
}

impl<R: Regularizer> RegularizerBuilder for StdRegularizerBuilder<R> {
    type Regularizer = R;
    type WithRegularizer<T: Regularizer> = StdRegularizerBuilder<T>;

    fn with_regularizer<T: Regularizer>(self, regularizer: T) -> Self::WithRegularizer<T> {
        StdRegularizerBuilder { regularizer }
    }

    fn build(self) -> Result<impl Regularizer, BuilderError> {
        Ok(self.regularizer)
    }
}
