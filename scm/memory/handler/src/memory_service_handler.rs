use memory_api::{
    MemorizerBuilder, MemorizerSvc, MemoryStore, MemoryError, LookupMemoryStoreRequest, LookupMemoryStoreResponse,
};
use no_memory_std::StdMemorizerSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryServiceHandler;

impl MemoryServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn lookup<P: MemoryStore>(
        provider: P,
        req: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        let svc = StdMemorizerSvc::<()>::builder(provider).build()?;
        svc.lookup(req)
    }
}
