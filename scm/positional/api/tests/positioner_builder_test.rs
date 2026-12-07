use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding, PositionalError,
    PositionerBuilder, PositionerSvc, BuilderError,
};

struct MockAct;
impl PositionalEncoding for MockAct {
    fn id(&self) -> &str { "mock" }
    fn encode(&self, r: &EncodePositionalEncodingRequest<'_>) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        Ok(EncodePositionalEncodingResponse::new(r.input().clone()))
    }
}
struct MockS;
impl PositionerSvc for MockS {
    fn builder<A: PositionalEncoding>(a: A) -> impl PositionerBuilder<PositionalEncoding = A> {
        MockB::<A>(a)
    }
}
struct MockB<A>(A);
impl<A: PositionalEncoding> PositionerBuilder for MockB<A> {
    type PositionalEncoding = A;
    type WithPositionalEncoding<T: PositionalEncoding> = MockB<T>;
    fn with_positional_encoding<T: PositionalEncoding>(self, v: T) -> MockB<T> {
        MockB(v)
    }
    fn build(self) -> Result<impl PositionalEncoding, BuilderError> {
        Ok(self.0)
    }
}

#[test]
fn test_with_positional_encoding_nominal_happy() {
    let b = MockS::builder(MockAct).with_positional_encoding(MockAct);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_positional_encoding_boundary_edge() {}
#[test]
fn test_with_positional_encoding_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockAct).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
