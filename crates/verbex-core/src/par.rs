//! Deterministic data parallelism and SIMD dispatch.
//!
//! Each parallel task computes a disjoint set of outputs with pure integer
//! code, so results are bit-identical for any thread count or instruction set.
//! (`tests/integration.rs::thread_count_does_not_change_output` checks this.)

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_PAR: Cell<bool> = const { Cell::new(false) };
}

/// Sets the worker count (0 = auto: `VERBEX_THREADS` or all cores).
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

pub fn threads() -> usize {
    if cfg!(target_family = "wasm") {
        return 1;
    }
    match THREADS.load(Ordering::Relaxed) {
        0 => std::env::var("VERBEX_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)),
        n => n,
    }
}

/// Splits `out` (rows of `row_len`) into contiguous row ranges and runs
/// `f(first_row, chunk)` on each, in parallel when worthwhile. Nested calls run
/// inline so outer parallelism (e.g. over fields) is not oversubscribed.
pub fn for_rows<T: Send>(out: &mut [T], row_len: usize, work_per_row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = if row_len == 0 { 0 } else { out.len() / row_len };
    let t = threads();
    let nested = IN_PAR.with(|p| p.get());
    // ~64k integer ops per thread is below thread-spawn cost.
    if nested || t <= 1 || rows < 2 || rows.saturating_mul(work_per_row) < 65_536 {
        f(0, out);
        return;
    }
    let t = t.min(rows);
    let per = rows.div_ceil(t);
    #[cfg(not(target_family = "wasm"))]
    std::thread::scope(|s| {
        for (k, chunk) in out.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || {
                IN_PAR.with(|p| p.set(true));
                f(k * per, chunk);
            });
        }
    });
    #[cfg(target_family = "wasm")]
    f(0, out);
}

/// Parallel map over `0..n`, results in index order.
pub fn map<R: Send + Default + Clone>(n: usize, work_per_item: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let mut out = vec![R::default(); n];
    for_rows(&mut out, 1, work_per_item, |first, chunk| {
        for (j, slot) in chunk.iter_mut().enumerate() {
            *slot = f(first + j);
        }
    });
    out
}

// ---------------------------------------------------------------------------
// SIMD dispatch for the int8 matrix kernel. The generic kernel is written so
// LLVM auto-vectorizes it; on x86 we additionally compile it with AVX2 and
// pick at runtime. Integer arithmetic makes every variant bit-identical.
// ---------------------------------------------------------------------------

#[inline(always)]
fn dot_generic(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// `out[r * n_out + o] = dot(x[r], w[o])` (raw i32 accumulators).
/// Micro-kernel: 4 input rows share each weight-row load.
#[inline(always)]
fn matmul_generic(w: &[i8], n_in: usize, x: &[i8], out: &mut [i32]) {
    let n_out = w.len() / n_in;
    let rows = x.len() / n_in;
    let mut r = 0;
    while r + 4 <= rows {
        let xs = &x[r * n_in..(r + 4) * n_in];
        let (x0, rest) = xs.split_at(n_in);
        let (x1, rest) = rest.split_at(n_in);
        let (x2, x3) = rest.split_at(n_in);
        for (o, wr) in w.chunks_exact(n_in).enumerate() {
            let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
            for ((((&wv, &p0), &p1), &p2), &p3) in wr.iter().zip(x0).zip(x1).zip(x2).zip(x3) {
                let wv = wv as i32;
                a0 += p0 as i32 * wv;
                a1 += p1 as i32 * wv;
                a2 += p2 as i32 * wv;
                a3 += p3 as i32 * wv;
            }
            out[r * n_out + o] = a0;
            out[(r + 1) * n_out + o] = a1;
            out[(r + 2) * n_out + o] = a2;
            out[(r + 3) * n_out + o] = a3;
        }
        r += 4;
    }
    for rr in r..rows {
        let xr = &x[rr * n_in..(rr + 1) * n_in];
        for (o, wr) in w.chunks_exact(n_in).enumerate() {
            out[rr * n_out + o] = dot_generic(xr, wr);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2")]
unsafe fn matmul_avx2(w: &[i8], n_in: usize, x: &[i8], out: &mut [i32]) {
    matmul_generic(w, n_in, x, out)
}

pub fn matmul(w: &[i8], n_in: usize, x: &[i8], out: &mut [i32]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked.
            return unsafe { matmul_avx2(w, n_in, x, out) };
        }
    }
    matmul_generic(w, n_in, x, out)
}
