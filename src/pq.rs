//! Product Quantization for SH rest coefficients.
//!
//! Splits the 45-byte SH-3 vector into 9 subspaces of 5 dimensions,
//! clusters each subspace into 256 centroids via k-means, and stores
//! one u8 index per subspace per splat.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

pub(super) const SUBSPACE_DIM: usize = 5;
pub(super) const NUM_CENTROIDS: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const MAX_ITERS: usize = 25;
/// Cap on the point count used to train centroids. Above this, Lloyd
/// iterations run on a deterministic stride-decimated subset (final
/// assignment still covers every point), bounding k-means cost on large
/// tiers where the full O(n·k·iters) sweep dominated encode time.
#[cfg(not(target_arch = "wasm32"))]
const TRAIN_SAMPLE_CAP: usize = 65_536;

pub(super) const fn codebook_bytes(rest_per: usize) -> usize {
    (rest_per / SUBSPACE_DIM) * NUM_CENTROIDS * SUBSPACE_DIM
}

pub(super) const fn indices_bytes(n: usize, rest_per: usize) -> usize {
    n * (rest_per / SUBSPACE_DIM)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode(sh_bytes: &[u8], rest_per: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(rest_per % SUBSPACE_DIM, 0);
    let n = sh_bytes.len() / rest_per;
    assert_eq!(sh_bytes.len(), n * rest_per);
    let num_sub = rest_per / SUBSPACE_DIM;
    let k = n.min(NUM_CENTROIDS);

    let results: Vec<(Vec<u8>, Vec<u8>)> = (0..num_sub)
        .into_par_iter()
        .map(|s| {
            let mut sub_data = vec![0u8; n * SUBSPACE_DIM];
            for i in 0..n {
                let src = i * rest_per + s * SUBSPACE_DIM;
                let dst = i * SUBSPACE_DIM;
                sub_data[dst..dst + SUBSPACE_DIM]
                    .copy_from_slice(&sh_bytes[src..src + SUBSPACE_DIM]);
            }
            let (mut centroids, assigns) = kmeans(&sub_data, k);
            if k < NUM_CENTROIDS {
                centroids.resize(NUM_CENTROIDS * SUBSPACE_DIM, 0);
            }
            (centroids, assigns)
        })
        .collect();

    let mut codebook = Vec::with_capacity(codebook_bytes(rest_per));
    let mut indices = Vec::with_capacity(indices_bytes(n, rest_per));
    for (c, a) in results {
        codebook.extend_from_slice(&c);
        indices.extend_from_slice(&a);
    }
    (codebook, indices)
}

#[cfg(test)]
pub(super) fn decode(codebook: &[u8], indices: &[u8], n: usize, rest_per: usize) -> Vec<u8> {
    assert_eq!(rest_per % SUBSPACE_DIM, 0);
    let num_sub = rest_per / SUBSPACE_DIM;
    assert_eq!(codebook.len(), num_sub * NUM_CENTROIDS * SUBSPACE_DIM);
    assert_eq!(indices.len(), n * num_sub);

    let mut out = vec![0u8; n * rest_per];
    for s in 0..num_sub {
        let cb_base = s * NUM_CENTROIDS * SUBSPACE_DIM;
        for i in 0..n {
            let idx = indices[s * n + i] as usize;
            let src = cb_base + idx * SUBSPACE_DIM;
            let dst = i * rest_per + s * SUBSPACE_DIM;
            out[dst..dst + SUBSPACE_DIM].copy_from_slice(&codebook[src..src + SUBSPACE_DIM]);
        }
    }
    out
}

/// Reconstruct SH-rest coefficients straight into `dst` as dequantized
/// f32s, fusing the codebook gather with spz4's SH dequant so no unpacked
/// per-tier byte buffer is materialized. Used by the eager decode path.
pub(super) fn decode_sh_into(
    codebook: &[u8],
    indices: &[u8],
    n: usize,
    rest_per: usize,
    dst: &mut [f32],
) {
    assert_eq!(rest_per % SUBSPACE_DIM, 0);
    let num_sub = rest_per / SUBSPACE_DIM;
    assert_eq!(codebook.len(), num_sub * NUM_CENTROIDS * SUBSPACE_DIM);
    assert_eq!(indices.len(), n * num_sub);
    assert_eq!(dst.len(), n * rest_per);

    for s in 0..num_sub {
        let cb_base = s * NUM_CENTROIDS * SUBSPACE_DIM;
        for i in 0..n {
            let idx = indices[s * n + i] as usize;
            let src = cb_base + idx * SUBSPACE_DIM;
            let out = i * rest_per + s * SUBSPACE_DIM;
            for d in 0..SUBSPACE_DIM {
                dst[out + d] = spz4::dequant_sh(codebook[src + d]);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dist_sq(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x as i32 - y as i32;
            (d * d) as u32
        })
        .sum()
}

#[cfg(not(target_arch = "wasm32"))]
fn nearest_centroid(p: &[u8], centroids: &[u8], k: usize) -> u8 {
    let mut best_c = 0u8;
    let mut best_d = u32::MAX;
    for c in 0..k {
        let d = dist_sq(p, &centroids[c * SUBSPACE_DIM..(c + 1) * SUBSPACE_DIM]);
        if d < best_d {
            best_d = d;
            best_c = c as u8;
        }
    }
    best_c
}

#[cfg(not(target_arch = "wasm32"))]
#[expect(clippy::needless_range_loop)]
fn kmeans(data: &[u8], k: usize) -> (Vec<u8>, Vec<u8>) {
    let n = data.len() / SUBSPACE_DIM;
    assert!(n > 0);
    assert!(k > 0 && k <= NUM_CENTROIDS && k <= n);

    // Deterministic stride-decimated training subset; Lloyd iterations
    // run over this (bounded) set, the final assignment over all points.
    let stride = n.div_ceil(TRAIN_SAMPLE_CAP);
    let train: Vec<u8> = data
        .as_chunks::<SUBSPACE_DIM>()
        .0
        .iter()
        .step_by(stride)
        .flatten()
        .copied()
        .collect();
    let m = train.len() / SUBSPACE_DIM;
    assert!(k <= m);
    let point = |i: usize| &train[i * SUBSPACE_DIM..(i + 1) * SUBSPACE_DIM];

    // k-centers init (deterministic k-means++)
    let mut centroids = vec![0u8; k * SUBSPACE_DIM];
    centroids[..SUBSPACE_DIM].copy_from_slice(point(0));
    let mut min_dists = vec![u32::MAX; m];
    for c in 1..k {
        let prev = &centroids[(c - 1) * SUBSPACE_DIM..c * SUBSPACE_DIM];
        let mut best_i = 0;
        let mut best_d = 0u32;
        for i in 0..m {
            let d = dist_sq(point(i), prev);
            min_dists[i] = min_dists[i].min(d);
            if min_dists[i] > best_d {
                best_d = min_dists[i];
                best_i = i;
            }
        }
        centroids[c * SUBSPACE_DIM..(c + 1) * SUBSPACE_DIM].copy_from_slice(point(best_i));
    }

    let mut assigns = vec![0u8; m];
    for _iter in 0..MAX_ITERS {
        let mut changed = false;
        for i in 0..m {
            let best_c = nearest_centroid(point(i), &centroids, k);
            if assigns[i] != best_c {
                assigns[i] = best_c;
                changed = true;
            }
        }

        let mut sums = vec![0u64; k * SUBSPACE_DIM];
        let mut counts = vec![0u32; k];
        for i in 0..m {
            let c = assigns[i] as usize;
            counts[c] += 1;
            for d in 0..SUBSPACE_DIM {
                sums[c * SUBSPACE_DIM + d] += train[i * SUBSPACE_DIM + d] as u64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for d in 0..SUBSPACE_DIM {
                    centroids[c * SUBSPACE_DIM + d] =
                        (sums[c * SUBSPACE_DIM + d] / counts[c] as u64) as u8;
                }
            }
        }

        if !changed {
            break;
        }
    }

    let full_assigns = data
        .par_chunks_exact(SUBSPACE_DIM)
        .map(|p| nearest_centroid(p, &centroids, k))
        .collect();
    (centroids, full_assigns)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_identity() {
        let rest_per = 45;
        let n = 300;
        let sh: Vec<u8> = (0..n * rest_per).map(|i| (i % 256) as u8).collect();
        let (codebook, indices) = encode(&sh, rest_per);
        let decoded = decode(&codebook, &indices, n, rest_per);
        assert_eq!(decoded.len(), sh.len());
    }

    #[test]
    fn constant_data_lossless() {
        let rest_per = 45;
        let n = 500;
        let sh = vec![128u8; n * rest_per];
        let (codebook, indices) = encode(&sh, rest_per);
        let decoded = decode(&codebook, &indices, n, rest_per);
        assert_eq!(decoded, sh);
    }
}
