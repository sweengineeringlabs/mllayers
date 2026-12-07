use state_cache_api::{
    StateCacherBuilder, StateCacherSvc, KvCacheStrategy, StateCacheError, AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse,
};
use standard_kv_std::StdStateCacherSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateCacheServiceHandler;

impl StateCacheServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn attend<P: KvCacheStrategy>(
        provider: P,
        req: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        let svc = StdStateCacherSvc::<()>::builder(provider).build()?;
        svc.attend(req)
    }
}
