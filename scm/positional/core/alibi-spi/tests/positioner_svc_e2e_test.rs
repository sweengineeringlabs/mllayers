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
fn test_builder_nominal_happy() {
    assert!(<SpiPositionerSvc as PositionerSvc>::builder(MockAct).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = SpiPositionerSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <SpiPositionerSvc as PositionerSvc>::builder::<MockAct>;
}
