use memory_handler::MemoryServiceHandler;

pub(crate) fn run() {
    let _handler = MemoryServiceHandler;
    println!("memory example via MemoryServiceHandler [std: no-memory-std | spi: hash-engram-spi]");
}
