use state_cache_handler::StateCacheServiceHandler;

pub(crate) fn run() {
    let _handler = StateCacheServiceHandler;
    println!("state_cache example via StateCacheServiceHandler [std: standard-kv-std | spi: recurrent-state-spi]");
}
