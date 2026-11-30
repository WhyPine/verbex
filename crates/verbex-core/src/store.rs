//! `.vbx` model container (DESIGN.md §8.4).
//!
//! Layout: `b"VBX\x01"` | u32 LE header length | header JSON | tensor blob.
//! All tensor data is little-endian. The Python exporter writes the same format.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAGIC: &[u8; 4] = b"VBX\x01";

/// Version of the integer arithmetic semantics (rounding, LUT domains, norm
/// fixed-point layout). Bump on ANY change that alters outputs for the same
/// weights; models exported for another version are refused, not misread.
/// History: 1 = RMSNorm reciprocal 2^24; 2 = RMSNorm reciprocal 2^30.
pub const SEMANTICS_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    I8,
    U8,
    I32,
    U32,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::I8 | DType::U8 => 1,
            DType::I32 | DType::U32 => 4,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TensorMeta {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    offset: usize,
}

#[derive(Serialize, Deserialize)]
struct Header {
    format: String,
    version: u32,
    config: serde_json::Value,
    scalars: BTreeMap<String, i64>,
    tensors: Vec<TensorMeta>,
    #[serde(default)]
    semantics: u32,
    #[serde(default)]
    meta: serde_json::Value,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Raw little-endian bytes.
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone, Debug, Default)]
pub struct TensorStore {
    pub config: serde_json::Value,
    pub meta: serde_json::Value,
    pub scalars: BTreeMap<String, i64>,
    pub tensors: BTreeMap<String, Tensor>,
}

impl TensorStore {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let err = |m: &str| Error::Model(m.to_string());
        if bytes.len() < 8 || &bytes[..4] != MAGIC {
            return Err(err("not a .vbx file (bad magic)"));
        }
        let hlen = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let hend = 8usize.checked_add(hlen).filter(|&e| e <= bytes.len()).ok_or_else(|| err("truncated header"))?;
        let header: Header = serde_json::from_slice(&bytes[8..hend]).map_err(|e| Error::Model(format!("bad header: {e}")))?;
        if header.format != "verbex" || header.version != 1 {
            return Err(err("unsupported model format version"));
        }
        if header.semantics != SEMANTICS_VERSION {
            return Err(Error::Model(format!(
                "model was exported for integer semantics v{}, this engine implements v{}; re-export it with a matching verbex-train",
                header.semantics, SEMANTICS_VERSION
            )));
        }
        let blob = &bytes[hend..];
        let mut tensors = BTreeMap::new();
        for t in header.tensors {
            let n: usize = t.shape.iter().product::<usize>() * t.dtype.size();
            let end = t.offset.checked_add(n).filter(|&e| e <= blob.len()).ok_or_else(|| Error::Model(format!("tensor {} out of bounds", t.name)))?;
            tensors.insert(t.name, Tensor { dtype: t.dtype, shape: t.shape, data: blob[t.offset..end].to_vec() });
        }
        Ok(TensorStore { config: header.config, meta: header.meta, scalars: header.scalars, tensors })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut metas = Vec::new();
        let mut blob = Vec::new();
        for (name, t) in &self.tensors {
            metas.push(TensorMeta { name: name.clone(), dtype: t.dtype, shape: t.shape.clone(), offset: blob.len() });
            blob.extend_from_slice(&t.data);
        }
        let header = Header {
            format: "verbex".into(),
            version: 1,
            config: self.config.clone(),
            scalars: self.scalars.clone(),
            tensors: metas,
            semantics: SEMANTICS_VERSION,
            meta: self.meta.clone(),
        };
        let hjson = serde_json::to_vec(&header).expect("header serializes");
        let mut out = Vec::with_capacity(8 + hjson.len() + blob.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(hjson.len() as u32).to_le_bytes());
        out.extend_from_slice(&hjson);
        out.extend_from_slice(&blob);
        out
    }

    fn get(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<&Tensor> {
        let t = self.tensors.get(name).ok_or_else(|| Error::Model(format!("missing tensor {name}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(Error::Model(format!(
                "tensor {name}: expected {dtype:?}{shape:?}, found {:?}{:?}",
                t.dtype, t.shape
            )));
        }
        Ok(t)
    }

    pub fn i8s(&self, name: &str, shape: &[usize]) -> Result<Vec<i8>> {
        Ok(self.get(name, DType::I8, shape)?.data.iter().map(|&b| b as i8).collect())
    }
    pub fn u8s(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        Ok(self.get(name, DType::U8, shape)?.data.clone())
    }
    pub fn i32s(&self, name: &str, shape: &[usize]) -> Result<Vec<i32>> {
        Ok(self.get(name, DType::I32, shape)?.data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn u32s(&self, name: &str, shape: &[usize]) -> Result<Vec<u32>> {
        Ok(self.get(name, DType::U32, shape)?.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn scalar(&self, name: &str) -> Result<i64> {
        self.scalars.get(name).copied().ok_or_else(|| Error::Model(format!("missing scalar {name}")))
    }

    pub fn put_i8(&mut self, name: &str, shape: &[usize], v: &[i8]) {
        self.tensors.insert(name.into(), Tensor { dtype: DType::I8, shape: shape.to_vec(), data: v.iter().map(|&x| x as u8).collect() });
    }
    pub fn put_u8(&mut self, name: &str, shape: &[usize], v: &[u8]) {
        self.tensors.insert(name.into(), Tensor { dtype: DType::U8, shape: shape.to_vec(), data: v.to_vec() });
    }
    pub fn put_i32(&mut self, name: &str, shape: &[usize], v: &[i32]) {
        self.tensors.insert(name.into(), Tensor { dtype: DType::I32, shape: shape.to_vec(), data: v.iter().flat_map(|x| x.to_le_bytes()).collect() });
    }
    pub fn put_u32(&mut self, name: &str, shape: &[usize], v: &[u32]) {
        self.tensors.insert(name.into(), Tensor { dtype: DType::U32, shape: shape.to_vec(), data: v.iter().flat_map(|x| x.to_le_bytes()).collect() });
    }
}
