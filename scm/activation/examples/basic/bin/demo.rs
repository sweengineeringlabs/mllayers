use activation_handler::ActivationServiceHandler;

pub(crate) fn run() {
    let _handler = ActivationServiceHandler;
    println!("activation example via ActivationServiceHandler [std: silu-std | spi: gelu-spi, relu-spi, sigmoid-spi, tanh-spi, softmax-spi]");
}
