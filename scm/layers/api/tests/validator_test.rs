use mlautograd::{MlError, MlResult};
use mllayer_api::validation::Validator;

struct OkVal;
impl Validator for OkVal {
    fn validate(&self) -> MlResult<()> {
        Ok(())
    }
}
struct ErrVal;
impl Validator for ErrVal {
    fn validate(&self) -> MlResult<()> {
        Err(MlError::InvalidConfig("bad".to_owned()))
    }
}

#[test]
fn test_validate_nominal_happy() {
    assert!(OkVal.validate().is_ok());
}
#[test]
fn test_validate_boundary_edge() {}
#[test]
fn test_validate_invalid_error() {
    assert!(ErrVal.validate().is_err());
}
