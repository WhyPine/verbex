//! Integer-only primitives (DESIGN.md §5).
//!
//! Every function here is a pure function of integers. Nothing in this module
//! (or `model.rs`) may use floating point; clippy enforces it. That is what
//! makes outputs bit-identical across CPUs, SIMD widths, thread counts and WASM.
#![deny(clippy::float_arithmetic)]

/// Round-half-away-from-zero arithmetic right shift.
#[inline]
pub fn rshift_round(x: i64, s: u32) -> i64 {
    if s == 0 {
        return x;
    }
    let half = 1i64 << (s - 1);
    if x >= 0 {
        (x + half) >> s
    } else {
        -((-x + half) >> s)
    }
}

/// Round-half-away-from-zero integer division (`b > 0`).
#[inline]
pub fn round_div(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

#[inline]
pub fn clamp_i8(x: i64) -> i8 {
    x.clamp(-127, 127) as i8
}

/// Requantize an accumulator to int8 with fixed-point multiplier `mult / 2^shift`.
#[inline]
pub fn requant(acc: i64, mult: i32, shift: u8) -> i8 {
    clamp_i8(rshift_round(acc * mult as i64, shift as u32))
}

/// Requantize to a wider integer (used for logits); no clamping to int8.
#[inline]
pub fn requant_wide(acc: i64, mult: i32, shift: u8) -> i64 {
    rshift_round(acc * mult as i64, shift as u32)
}

/// Exact floor square root.
pub fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    // Newton iteration on integers, starting from a power of two >= sqrt(n).
    let bits = 64 - n.leading_zeros();
    let mut x = 1u64 << bits.div_ceil(2);
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    // Integer addition is associative: any summation order (SIMD, unrolled)
    // yields the same result, so the compiler may vectorize freely.
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// Quantized linear layer parameters.
#[derive(Clone, Debug)]
pub struct QLinear {
    pub n_in: usize,
    pub n_out: usize,
    /// Row-major `[n_out][n_in]`.
    pub w: Vec<i8>,
    pub bias: Vec<i32>,
    pub mult: Vec<i32>,
    pub shift: Vec<u8>,
}

impl QLinear {
    /// int8 -> int8.
    pub fn forward(&self, x: &[i8], out: &mut [i8]) {
        debug_assert_eq!(x.len(), self.n_in);
        debug_assert_eq!(out.len(), self.n_out);
        for o in 0..self.n_out {
            let row = &self.w[o * self.n_in..(o + 1) * self.n_in];
            let acc = dot_i8(row, x) as i64 + self.bias[o] as i64;
            out[o] = requant(acc, self.mult[o], self.shift[o]);
        }
    }

    pub fn forward_vec(&self, x: &[i8]) -> Vec<i8> {
        let mut out = vec![0i8; self.n_out];
        self.forward(x, &mut out);
        out
    }

    /// Batched forward over `x.len() / n_in` rows (flat, row-major), parallel
    /// over rows and SIMD-dispatched. Bit-identical to calling `forward` per row.
    pub fn forward_rows(&self, x: &[i8]) -> Vec<i8> {
        debug_assert_eq!(x.len() % self.n_in, 0);
        let rows = x.len() / self.n_in;
        let mut out = vec![0i8; rows * self.n_out];
        crate::par::for_rows(&mut out, self.n_out, self.n_in * self.n_out, |first, chunk| {
            let n = chunk.len() / self.n_out;
            let mut acc = vec![0i32; chunk.len()];
            crate::par::matmul(&self.w, self.n_in, &x[first * self.n_in..(first + n) * self.n_in], &mut acc);
            for (i, (o, &a)) in chunk.iter_mut().zip(&acc).enumerate() {
                let c = i % self.n_out;
                *o = requant(a as i64 + self.bias[c] as i64, self.mult[c], self.shift[c]);
            }
        });
        out
    }
}

/// Integer RMSNorm. The input scale cancels, so one static output scale suffices.
/// `y_i = rshift_round(x_i * g_i * floor(2^30 / r), shift)` with
/// `r = max(1, isqrt(sum(x^2) * 2^16 / d))` (= 256 * rms). The exporter sets
/// `g_i = round(gamma_i / s_out * 2^(shift - 22))`; requires `|g_i| < 2^20`.
pub fn rmsnorm(x: &[i8], g_mult: &[i32], shift: u8, out: &mut [i8]) {
    let d = x.len() as u64;
    let ss: u64 = x.iter().map(|&v| (v as i64 * v as i64) as u64).sum();
    let r = isqrt(ss * 65536 / d).max(1) as i64;
    let inv = (1i64 << 30) / r;
    for i in 0..x.len() {
        out[i] = clamp_i8(rshift_round(x[i] as i64 * g_mult[i] as i64 * inv, shift as u32));
    }
}

/// Integer softmax over fixed-point logits.
///
/// `exp_lut[k] ~= round(2^16 * exp(-k / LOGIT_RES))`, baked by the exporter.
/// Returns probabilities with denominator `2^15` (sum may be slightly < 2^15).
pub fn softmax(logits: &[i64], exp_lut: &[u32; 256], out: &mut [u32]) {
    let max = logits.iter().copied().max().unwrap_or(0);
    let mut sum: u64 = 0;
    for (i, &l) in logits.iter().enumerate() {
        let d = (max - l).clamp(0, 255) as usize;
        out[i] = exp_lut[d];
        sum += exp_lut[d] as u64;
    }
    let sum = sum.max(1);
    for p in out.iter_mut() {
        *p = ((*p as u64) << 15).checked_div(sum).unwrap_or(0) as u32;
    }
}

/// int8 -> int8 lookup (GELU and friends).
#[inline]
pub fn lut_i8(x: i8, lut: &[i8; 256]) -> i8 {
    lut[(x as i16 + 128) as usize]
}

/// Residual add with independent rescaling of both operands.
#[inline]
pub fn add_requant(a: i8, ma: i32, sa: u8, b: i8, mb: i32, sb: u8) -> i8 {
    clamp_i8(
        rshift_round(a as i64 * ma as i64, sa as u32) + rshift_round(b as i64 * mb as i64, sb as u32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding() {
        assert_eq!(rshift_round(5, 1), 3); // 2.5 -> 3
        assert_eq!(rshift_round(-5, 1), -3); // -2.5 -> -3
        assert_eq!(rshift_round(4, 1), 2);
        assert_eq!(rshift_round(7, 0), 7);
        assert_eq!(round_div(7, 2), 4);
        assert_eq!(round_div(-7, 2), -4);
        assert_eq!(round_div(6, 4), 2);
    }

    #[test]
    fn isqrt_exact() {
        for n in 0u64..10_000 {
            let r = isqrt(n);
            assert!(r * r <= n && (r + 1) * (r + 1) > n, "n={n}");
        }
        let big = u64::MAX;
        let r = isqrt(big);
        assert_eq!(r, 4_294_967_295);
    }

    #[test]
    fn softmax_sums_near_one() {
        let mut lut = [0u32; 256];
        // Fake LUT: 2^16 >> (k/16) (integer-only, adequate for the test).
        for (k, v) in lut.iter_mut().enumerate() {
            *v = 65536u32 >> (k / 16).min(31);
        }
        let mut out = [0u32; 3];
        softmax(&[0, 0, -1000], &lut, &mut out);
        assert_eq!(out[0], out[1]);
        assert!(out[0] + out[1] + out[2] <= 1 << 15);
        assert!(out[0] + out[1] + out[2] >= (1 << 15) - 3);
    }

    #[test]
    fn requant_clamps() {
        assert_eq!(requant(1 << 30, 1, 0), 127);
        assert_eq!(requant(-(1 << 30), 1, 0), -127);
    }
}
