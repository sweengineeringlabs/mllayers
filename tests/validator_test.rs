use mlautograd::{MlError, MlResult};
use mllayers::Validator;

struct OkValidator;
impl Validator for OkValidator {
    fn validate(&self) -> MlResult<()> {
        Ok(())
    }
}

struct ErrValidator;
impl Validator for ErrValidator {
    fn validate(&self) -> MlResult<()> {
        Err(MlError::InvalidConfig("invalid".to_owned()))
    }
}

#[test]
fn test_validator_ok_and_err() {
    assert!(OkValidator.validate().is_ok());
    assert!(ErrValidator.validate().is_err());
}
