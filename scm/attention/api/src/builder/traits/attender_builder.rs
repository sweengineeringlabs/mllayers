use crate::{AttenderSvc, AttentionBlock, BuilderError};

/// Type-state builder contract for constructing an [`AttenderSvc`].
///
/// ```compile_fail,E0277
/// use attention_api::AttenderBuilder;
/// struct NotAnImpl;
/// fn f<B: AttenderBuilder>(b: B) { let _ = b.with_attention_block(NotAnImpl); }
/// ```
pub trait AttenderBuilder: Sized {
    type AttentionBlock: AttentionBlock;
    type WithAttentionBlock<T: AttentionBlock>: AttenderBuilder<AttentionBlock = T>;

    fn with_attention_block<T: AttentionBlock>(
        self,
        attention_block: T,
    ) -> Self::WithAttentionBlock<T>;
    fn build(self) -> Result<impl AttenderSvc, BuilderError>;
}
