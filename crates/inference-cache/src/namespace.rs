use serde::{Deserialize, Serialize};

/// Precision of stored KV-cache tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvDtype {
    F32,
    F16,
    Bf16,
    Fp8,
}

/// Strict isolation boundary for prefix-cache sharing.
///
/// Two requests may share radix KV-cache blocks if and only if they have an identical
/// `CacheNamespaceKey`. This guarantees no cross-tenant data leakage and no KV
/// contamination across models, LoRA adapters, RoPE configurations, or KV dtypes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheNamespaceKey {
    pub model_id: String,
    pub tenant_id: String,
    pub adapter_id: Option<String>,
    pub rope_config_hash: u64,
    pub kv_dtype: KvDtype,
}

impl CacheNamespaceKey {
    pub fn new(
        model_id: impl Into<String>,
        tenant_id: impl Into<String>,
        adapter_id: Option<String>,
        rope_config_hash: u64,
        kv_dtype: KvDtype,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            tenant_id: tenant_id.into(),
            adapter_id,
            rope_config_hash,
            kv_dtype,
        }
    }

    pub fn default_for_model(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            tenant_id: "default".to_string(),
            adapter_id: None,
            rope_config_hash: 0x517cc1b727220a95,
            kv_dtype: KvDtype::Bf16,
        }
    }
}
