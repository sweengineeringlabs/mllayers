use attention_handler::AttentionServiceHandler;

pub(crate) fn run() {
    let _handler = AttentionServiceHandler;
    println!("attention example via AttentionServiceHandler [std: full-gqa-std | spi: gated-deltanet-spi]");
}
