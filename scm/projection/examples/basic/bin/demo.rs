use projection_handler::ProjectionServiceHandler;

pub(crate) fn run() {
    let _handler = ProjectionServiceHandler;
    println!("projection example via ProjectionServiceHandler [std: linear-std | spi: conv1d-spi, lora-linear-spi]");
}
