use normalization_handler::NormalizationServiceHandler;

pub(crate) fn run() {
    let _handler = NormalizationServiceHandler;
    println!("normalization example via NormalizationServiceHandler [std: layer-norm-std | spi: batch-norm1d-spi, rms-norm-spi]");
}
