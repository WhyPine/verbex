//! Deterministic random model generator (integer-only) for tests, demos and the
//! cross-platform determinism suite. The weights are meaningless; the point is
//! that every platform must produce byte-identical outputs from them.

use crate::model::{param_spec, Config};
use crate::store::{DType, TensorStore};

/// SplitMix64 PRNG.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn i8(&mut self) -> i8 {
        ((self.next_u64() % 255) as i64 - 127) as i8
    }
}

fn ilog2_ceil(n: usize) -> u32 {
    usize::BITS - (n.max(1) - 1).leading_zeros()
}

/// Builds a random `TensorStore` for `config` with activation scales chosen so
/// that values neither saturate nor collapse to zero.
pub fn random_store(config: &Config, seed: u64) -> TensorStore {
    let mut rng = Rng::new(seed);
    let spec = param_spec(config);
    let mut s = TensorStore {
        config: serde_json::to_value(config).unwrap(),
        meta: serde_json::json!({"kind": "random", "seed": seed}),
        ..Default::default()
    };
    let dh = config.d_model / config.n_heads;
    for t in &spec.tensors {
        let n: usize = t.shape.iter().product();
        let name = t.name.as_str();
        match t.dtype {
            DType::I8 if name.ends_with(".gelu") => {
                // Integer GELU-ish: identity for x >= 0, x/8 for x < 0.
                let v: Vec<i8> = (0..256).map(|i| { let x = i as i32 - 128; (if x >= 0 { x } else { x / 8 }) as i8 }).collect();
                s.put_i8(name, &t.shape, &v);
            }
            DType::I8 => {
                let v: Vec<i8> = (0..n).map(|_| rng.i8()).collect();
                s.put_i8(name, &t.shape, &v);
            }
            DType::U8 => {
                // `<linear>.shift`: scale down by ~127 * sqrt(n_in) * 1.5, with mult 256.
                let n_in = spec.tensors.iter().find(|w| w.name == name.replace(".shift", ".w")).map(|w| w.shape[1]).unwrap_or(1);
                let sh = 8 + 8 + ilog2_ceil(n_in).div_ceil(2) as u8;
                s.put_u8(name, &t.shape, &vec![sh; n]);
            }
            DType::I32 if name.ends_with(".mult") => s.put_i32(name, &t.shape, &vec![256; n]),
            DType::I32 if name.ends_with(".g") => s.put_i32(name, &t.shape, &vec![40; n]),
            DType::I32 => s.put_i32(name, &t.shape, &vec![0; n]), // biases, margins
            DType::U32 => {
                // exp LUT stand-in: 2^16 halving every 11 steps (~exp(-k/16)).
                let v: Vec<u32> = (0..256u32).map(|k| 65536u32 >> (k / 11)).collect();
                s.put_u32(name, &t.shape, &v);
            }
        }
    }
    for name in &spec.scalars {
        let v: i64 = if name == "emb.mult" {
            256
        } else if name == "emb.shift" {
            8 + 2
        } else if name.ends_with("norm1.shift") || name.ends_with("norm2.shift") || name.ends_with("norm.shift") {
            22
        } else if name.ends_with("attn.score_mult") || name.ends_with("attn.out_mult") {
            1
        } else if name.ends_with("attn.score_shift") {
            9 + ilog2_ceil(dh).div_ceil(2) as i64
        } else if name.ends_with("attn.out_shift") {
            15
        } else if name.ends_with(".ma") || name.ends_with(".mb") {
            1
        } else if name.ends_with(".sa") || name.ends_with(".sb") {
            1
        } else if name.ends_with(".mult") {
            1
        } else if name.ends_with(".shift") {
            10
        } else {
            0 // null.bias
        };
        s.scalars.insert(name.clone(), v);
    }
    s
}

/// Serialized random model (`.vbx` bytes).
pub fn random_model_bytes(config: &Config, seed: u64) -> Vec<u8> {
    random_store(config, seed).to_bytes()
}
