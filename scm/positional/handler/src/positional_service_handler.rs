use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding, PositionalError,
    PositionerBuilder, PositionerSvc,
};
use rope_std::StdPositionerSvc;

/// Stateless dispatch handler routing `PositionalEncoding` operations to [`StdPositionerSvc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionalServiceHandler;

impl PositionalServiceHandler {
    /// Dispatches `encode` through [`StdPositionerSvc`].
    pub fn encode<A: PositionalEncoding>(
        provider: A,
        req: &EncodePositionalEncodingRequest<'_>,
    ) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        let act = StdPositionerSvc::<()>::builder(provider).build()?;
        act.encode(req)
    }
}
