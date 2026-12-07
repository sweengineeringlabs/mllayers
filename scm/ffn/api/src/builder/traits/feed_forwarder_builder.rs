use crate::{BuilderError, FfnBlock};

/// Type-state builder contract for constructing a [`FfnBlock`].
///
/// ```compile_fail,E0277
/// use ffn_api::FeedForwarderBuilder;
/// struct NotAnImpl;
/// fn f<B: FeedForwarderBuilder>(b: B) { let _ = b.with_ffn_block(NotAnImpl); }
/// ```
pub trait FeedForwarderBuilder: Sized {
    type FfnBlock: FfnBlock;
    type WithFfnBlock<T: FfnBlock>: FeedForwarderBuilder<FfnBlock = T>;

    fn with_ffn_block<T: FfnBlock>(self, ffn_block: T) -> Self::WithFfnBlock<T>;
    fn build(self) -> Result<impl FfnBlock, BuilderError>;
}
