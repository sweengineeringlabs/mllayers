use alibi_spi::SpiPositionerSvc;
use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding, PositionalError,
    PositionerBuilder, PositionerSvc,
};

struct MockAct;
impl PositionalEncoding for MockAct {
    fn id(&self) -> &str { "mock" }
    fn encode(&self, r: &EncodePositionalEncodingRequest<'_>) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        Ok(EncodePositionalEncodingResponse::new(r.input().clone()))
    }
}

#[test]
fn test_with_positional_encoding_nominal_happy() {
    assert!(<SpiPositionerSvc as PositionerSvc>::builder(MockAct).with_positional_encoding(MockAct).build().is_ok());
}
#[test]
fn test_with_positional_encoding_boundary_edge() {}
#[test]
fn test_with_positional_encoding_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiPositionerSvc as PositionerSvc>::builder(MockAct).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
