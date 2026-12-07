use super::regularizer_local::DropoutBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use rand::Rng;
use regularization_api::{
    RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse, Regularizer,
};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct StdRegularizer {
    pub(crate) p: f32,
    pub(crate) training: AtomicBool,
}

impl Default for StdRegularizer {
    fn default() -> Self {
        Self {
            p: 0.1,
            training: AtomicBool::new(true),
        }
    }
}

impl Regularizer for StdRegularizer {
    fn id(&self) -> &str {
        "dropout"
    }

    fn regularize(
        &self,
        request: &RegularizeRegularizerRequest<'_>,
    ) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        let input = request.input();
        if !self.training.load(Ordering::Relaxed) || self.p == 0.0 {
            return Ok(RegularizeRegularizerResponse::new(input.clone()));
        }
        let scale = 1.0 / (1.0 - self.p);
        let mut rng = rand::thread_rng();
        let mask_data: Vec<f32> = (0..input.numel())
            .map(|_| if rng.r#gen::<f32>() >= self.p { scale } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask_data, input.shape().to_vec())
            .map_err(|e| RegularizationError::InvalidConfig(e.to_string()))?;
        let output = input
            .mul_raw(&mask)
            .map_err(|e| RegularizationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(DropoutBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![mask],
            });
        }
        Ok(RegularizeRegularizerResponse::new(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dropout_eval_and_train_invariants() {
        let reg = StdRegularizer::default();
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).expect("tensor");
        let y_train = reg.regularize(&RegularizeRegularizerRequest::new(&x)).expect("train").output().to_vec();
        assert_eq!(y_train.len(), 4);
        assert!(y_train.iter().all(|v| v.is_finite()));

        reg.training.store(false, Ordering::Relaxed);
        let y_eval = reg.regularize(&RegularizeRegularizerRequest::new(&x)).expect("eval").output().to_vec();
        assert_eq!(y_eval, vec![1.0, 2.0, 3.0, 4.0]);
    }
}
