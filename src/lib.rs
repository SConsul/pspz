//! Progressive SPZ codec (`NGPR` wire magic).
//!
//! Splats are sorted most-significant-first and written in geometric tiers,
//! each tier a complete splat-subset (all 6 attributes, attribute-major,
//! one ZSTD blob). A streaming reader decodes tier-by-tier so a small prefix
//! (~1 % of splats) renders a complete coarse scene, densifying as later
//! tiers arrive — the progressive-JPEG analog for splats. Reorder is safe:
//! the render depth-sorts every frame, and a global reorder only perturbs
//! the (non-commutative, no-canonical-order) composite of coincident splats
//! — visually equivalent, as PlayCanvas's spatial-sort SOGS demonstrates.
//!
//! Layered on top of the Niantic SPZ v4 per-stream encodings from [`spz4`].

mod columns;
#[cfg(not(target_arch = "wasm32"))]
mod coverage;
mod decode;
mod pq;
mod stream;
mod tier;
mod zstd_push;

pub use columns::{Planes, SH_CENTROIDS, SH_SUBSPACE_DIM, SH_SUBSPACES, ShColumns, TierColumns};
#[cfg(not(target_arch = "wasm32"))]
pub use decode::read_file;
pub use decode::{
    ProgAccum, ProgHeader, ProgTier, decode_tier, decode_tier_into, parse_header, read_bytes,
};
pub use stream::{
    CompactEvent, StreamEvent, StreamingDecoder, TierDecompressor, TierPiece, TierSplitter,
};
pub use tier::DecompressedTier;

#[cfg(not(target_arch = "wasm32"))]
use gaussamer_types::{Gaussians, ShDegree};
#[cfg(not(target_arch = "wasm32"))]
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use spz4::{
    FRACTIONAL_BITS, byte_shuffle, encode_alphas, encode_colors, encode_positions,
    encode_rotations_compact, encode_scales, encode_sh, morton_order_slice, sparsify_sh,
    zstd_compress,
};

pub const MAGIC: [u8; 4] = *b"NGPR";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 16;
pub const FLAG_PQ: u8 = 0x04;
pub const FLAG_SHUFFLE: u8 = 0x02;
pub const FLAG_SPATIAL: u8 = 0x01;

pub const DEFAULT_TIER_FRACS: &[f32] = &[0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0];

/// Camera view cone for frustum-aware spatial ordering.
/// All coordinates in raw dataset space (before sidecar transform).
#[cfg(not(target_arch = "wasm32"))]
pub struct ViewCamera {
    pub eye: Vec3,
    pub forward: Vec3,
    pub cos_half_fov: f32,
}

/// Spatial ordering strategy for progressive encoding.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub enum SpatialMode {
    /// Hard frustum cone: in-cone splats get `+weight - 2·ln(dist)`,
    /// out-of-cone splats keep base importance only.
    Cone { weight: f32 },
    /// Smooth projected screen contribution: score blends base
    /// importance with angular proximity to the view center and
    /// distance attenuation. `weight` scales the spatial term.
    Projected { weight: f32 },
    /// Spatial for the first `budget` fraction of splats,
    /// importance ordering for the rest.  Fixes the mid-tier PSNR
    /// dip that full-spatial causes at 12-25 %.
    Hybrid { weight: f32, budget: f32 },
}

/// Encoder ordering strategy. Selects between pure importance,
/// distance-augmented importance (`ViewDependent`), and frustum-aware
/// spatial modes.
#[cfg(not(target_arch = "wasm32"))]
pub enum Ordering {
    /// Grid-stratified importance: guarantees every occupied region of the
    /// scene bbox contributes its best splats to early tiers, so a K<N prefix
    /// thins uniformly instead of dropping a whole low-scoring region as a
    /// coherent hole. See [`coverage`].
    Coverage,
    /// Coverage skeleton for the first `budget` fraction of splats, plain
    /// importance for the tail. Best-of-both: no prefix hole at low fractions
    /// (like [`Ordering::Coverage`]) while recovering dense-region detail at
    /// high fractions (like [`Ordering::Importance`]). See [`coverage`].
    CoverageHybrid {
        budget: f32,
    },
    Importance,
    Spatial {
        camera: ViewCamera,
        mode: SpatialMode,
    },
    ViewDependent {
        camera_eye: Vec3,
        dist_weight: f32,
    },
}

// ---------------------------------------------------------------------------
// Encoder path — native-only. The `to_pspz` CLI + tests are the only
// callers; the web viewer decodes but never encodes.
// ---------------------------------------------------------------------------

/// Per-splat importance: `ln(sigmoid(opacity)) + Σ log-scale − min log-scale`
/// = log-space opacity × footprint-area (the two largest scale axes).
#[cfg(not(target_arch = "wasm32"))]
fn raw_importance(g: &Gaussians, i: usize) -> f32 {
    let p = 1.0 / (1.0 + (-g.opacity[i]).exp());
    let s = g.scale[i];
    let min_scale = s.x.min(s.y).min(s.z);
    p.ln() + s.x + s.y + s.z - min_scale
}

/// Descending importance permutation: most visually significant splats
/// first. Score = `sigmoid(opacity) · exp(Σ log-scale)` (coverage-weighted
/// brightness) in log-space to avoid overflow.
///
/// When `camera_eye` is provided, the score is augmented with a
/// distance term promoting splats near the initial viewpoint.
/// `dist_weight` controls strength: 0 = pure importance, 2 = full
/// projected-area model (∝ 1/dist²).
#[cfg(not(target_arch = "wasm32"))]
fn importance_order(g: &Gaussians, camera_eye: Option<Vec3>, dist_weight: f32) -> Vec<usize> {
    let log_score = |i: usize| -> f32 {
        let base = raw_importance(g, i);
        match camera_eye {
            Some(eye) => {
                let dist = (g.positions[i] - eye).length().max(0.01);
                base - dist_weight * dist.ln()
            }
            None => base,
        }
    };
    let mut order: Vec<usize> = (0..g.count()).collect();
    order.sort_unstable_by(|&a, &b| log_score(b).total_cmp(&log_score(a)).then(a.cmp(&b)));
    order
}

#[cfg(not(target_arch = "wasm32"))]
fn spatial_importance_order(g: &Gaussians, camera: &ViewCamera, mode: &SpatialMode) -> Vec<usize> {
    let base_score = |i: usize| -> f32 { raw_importance(g, i) };
    let spatial_score = |i: usize, weight: f32| -> f32 {
        let base = base_score(i);
        let to_splat = g.positions[i] - camera.eye;
        let dist = to_splat.length().max(0.01);
        let cos_angle = to_splat.dot(camera.forward) / dist;
        if cos_angle >= camera.cos_half_fov {
            base + weight - 2.0 * dist.ln()
        } else {
            base
        }
    };
    match *mode {
        SpatialMode::Cone { weight } => {
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.sort_unstable_by(|&a, &b| {
                spatial_score(b, weight)
                    .total_cmp(&spatial_score(a, weight))
                    .then(a.cmp(&b))
            });
            order
        }
        SpatialMode::Projected { weight } => {
            let proj = |i: usize| -> f32 {
                let base = base_score(i);
                let to_splat = g.positions[i] - camera.eye;
                let dist = to_splat.length().max(0.01);
                let cos_angle = to_splat.dot(camera.forward) / dist;
                if cos_angle > 0.0 {
                    base + weight * cos_angle - 2.0 * dist.ln()
                } else {
                    base - weight
                }
            };
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.sort_unstable_by(|&a, &b| proj(b).total_cmp(&proj(a)).then(a.cmp(&b)));
            order
        }
        SpatialMode::Hybrid { weight, budget } => {
            let budget_count = ((g.count() as f32 * budget).round() as usize).min(g.count());
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.select_nth_unstable_by(budget_count, |&a, &b| {
                spatial_score(b, weight).total_cmp(&spatial_score(a, weight))
            });
            order[..budget_count].sort_unstable_by(|&a, &b| {
                spatial_score(b, weight)
                    .total_cmp(&spatial_score(a, weight))
                    .then(a.cmp(&b))
            });
            order[budget_count..]
                .sort_unstable_by(|&a, &b| base_score(b).total_cmp(&base_score(a)).then(a.cmp(&b)));
            order
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn reorder(g: &Gaussians, order: &[usize]) -> Gaussians {
    let rest_per = g.sh_degree.rest_floats_per_gaussian();
    let mut sh_rest = Vec::with_capacity(g.sh_rest.len());
    for &i in order {
        sh_rest.extend_from_slice(&g.sh_rest[i * rest_per..(i + 1) * rest_per]);
    }
    Gaussians::new(
        order.iter().map(|&i| g.opacity[i]).collect(),
        order.iter().map(|&i| g.positions[i]).collect(),
        order.iter().map(|&i| g.rotation[i]).collect(),
        order.iter().map(|&i| g.scale[i]).collect(),
        order.iter().map(|&i| g.sh_dc[i]).collect(),
        g.sh_degree,
        sh_rest,
    )
}

/// Longer tiers are split, because readers decompress tiers in parallel and hold each one in memory
/// whole.
#[cfg(not(target_arch = "wasm32"))]
const MAX_TIER_SPLATS: usize = 1 << 19;

/// Tier boundaries `[0, …, count]` from the given fractions, deduped so a
/// small scene never emits empty tiers.
#[cfg(not(target_arch = "wasm32"))]
fn prog_tier_bounds(count: usize, fracs: &[f32]) -> Vec<usize> {
    let mut bounds = vec![0usize];
    for &f in fracs {
        let b = ((count as f32 * f).round() as usize).min(count);
        if b > *bounds.last().unwrap() {
            bounds.push(b);
        }
    }
    if *bounds.last().unwrap() != count {
        bounds.push(count);
    }
    bounds
}

#[cfg(not(target_arch = "wasm32"))]
const fn pq_flags(sh_degree: ShDegree) -> u8 {
    let rest_per = sh_degree.rest_floats_per_gaussian();
    if rest_per > 0 && rest_per.is_multiple_of(pq::SUBSPACE_DIM) {
        FLAG_PQ
    } else {
        0
    }
}

/// Top-level encoder — pick an ordering strategy, sort splats, and emit
/// an NGPR file.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode(gaussians: &Gaussians, tier_fracs: &[f32], ordering: &Ordering) -> Vec<u8> {
    match ordering {
        Ordering::Coverage => encode_progressive_coverage(gaussians, tier_fracs),
        Ordering::CoverageHybrid { budget } => {
            encode_progressive_coverage_hybrid(gaussians, *budget, tier_fracs)
        }
        Ordering::Importance => encode_progressive(gaussians, None, 0.0, tier_fracs),
        Ordering::Spatial { camera, mode } => {
            encode_progressive_spatial(gaussians, camera, mode, tier_fracs)
        }
        Ordering::ViewDependent {
            camera_eye,
            dist_weight,
        } => encode_progressive(gaussians, Some(*camera_eye), *dist_weight, tier_fracs),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_file(
    path: &std::path::Path,
    gaussians: &Gaussians,
    tier_fracs: &[f32],
    ordering: &Ordering,
) {
    use std::io::Write;
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&encode(gaussians, tier_fracs, ordering))
        .unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_progressive(
    gaussians: &Gaussians,
    camera_eye: Option<Vec3>,
    dist_weight: f32,
    tier_fracs: &[f32],
) -> Vec<u8> {
    let g = reorder(
        gaussians,
        &importance_order(gaussians, camera_eye, dist_weight),
    );
    write_progressive_tiers(&g, tier_fracs, FLAG_SHUFFLE | pq_flags(g.sh_degree))
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_progressive_coverage(gaussians: &Gaussians, tier_fracs: &[f32]) -> Vec<u8> {
    let g = reorder(gaussians, &coverage::coverage_order(gaussians));
    write_progressive_tiers(&g, tier_fracs, FLAG_SHUFFLE | pq_flags(g.sh_degree))
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_progressive_coverage_hybrid(
    gaussians: &Gaussians,
    budget: f32,
    tier_fracs: &[f32],
) -> Vec<u8> {
    let g = reorder(
        gaussians,
        &coverage::coverage_hybrid_order(gaussians, budget),
    );
    write_progressive_tiers(&g, tier_fracs, FLAG_SHUFFLE | pq_flags(g.sh_degree))
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_progressive_spatial(
    gaussians: &Gaussians,
    camera: &ViewCamera,
    mode: &SpatialMode,
    tier_fracs: &[f32],
) -> Vec<u8> {
    let g = reorder(
        gaussians,
        &spatial_importance_order(gaussians, camera, mode),
    );
    write_progressive_tiers(
        &g,
        tier_fracs,
        FLAG_SHUFFLE | FLAG_SPATIAL | pq_flags(g.sh_degree),
    )
}

/// Encode the splats `order` as one tier: quantize + byte-shuffle every
/// attribute, and emit one ZSTD blob. Large tiers pick the smaller of the
/// PQ and plain SH encodings; the returned triple is
/// `(splat_count, uncompressed_len, compressed_blob)`.
#[cfg(not(target_arch = "wasm32"))]
fn encode_tier(
    g: &Gaussians,
    order: &[usize],
    rest_per: usize,
    fixed_scale: f32,
    flags: u8,
) -> (usize, usize, Vec<u8>) {
    let positions: Vec<Vec3> = order.iter().map(|&i| g.positions[i]).collect();
    let opacity: Vec<f32> = order.iter().map(|&i| g.opacity[i]).collect();
    let sh_dc: Vec<Vec3> = order.iter().map(|&i| g.sh_dc[i]).collect();
    let scale: Vec<Vec3> = order.iter().map(|&i| g.scale[i]).collect();
    let rotation: Vec<[f32; 4]> = order.iter().map(|&i| g.rotation[i]).collect();
    let sh_tier: Vec<f32> = order
        .iter()
        .flat_map(|&i| {
            let base = i * rest_per;
            g.sh_rest[base..base + rest_per].iter().copied()
        })
        .collect();
    let sh_encoded = encode_sh(&sparsify_sh(&sh_tier));
    let mut non_sh = Vec::new();
    non_sh.extend_from_slice(&byte_shuffle(&encode_positions(&positions, fixed_scale), 9));
    non_sh.extend_from_slice(&encode_alphas(&opacity));
    non_sh.extend_from_slice(&byte_shuffle(&encode_colors(&sh_dc), 3));
    non_sh.extend_from_slice(&byte_shuffle(&encode_scales(&scale), 3));
    non_sh.extend_from_slice(&byte_shuffle(&encode_rotations_compact(&rotation), 4));

    let tier_count = order.len();
    let try_pq = flags & FLAG_PQ != 0 && tier_count >= 100_000;
    if try_pq {
        let (codebook, indices) = pq::encode(&sh_encoded, rest_per);
        let mut raw_pq = non_sh.clone();
        raw_pq.extend_from_slice(&codebook);
        raw_pq.extend_from_slice(&indices);
        let mut raw_plain = non_sh;
        raw_plain.extend_from_slice(&sh_encoded);

        // Compress both candidates concurrently: on the big tiers the plain
        // blob dominates the whole encode's critical path, so overlapping
        // the (smaller) PQ blob with it is free.
        let (comp_pq, comp_plain) =
            rayon::join(|| zstd_compress(&raw_pq), || zstd_compress(&raw_plain));
        if comp_pq.len() * 10 < comp_plain.len() * 9 {
            (tier_count, raw_pq.len(), comp_pq)
        } else {
            (tier_count, raw_plain.len(), comp_plain)
        }
    } else {
        non_sh.extend_from_slice(&sh_encoded);
        let comp = zstd_compress(&non_sh);
        (tier_count, non_sh.len(), comp)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_progressive_tiers(g: &Gaussians, fracs: &[f32], flags: u8) -> Vec<u8> {
    let count = g.count();
    let sh_degree = g.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = (1u32 << FRACTIONAL_BITS) as f32;
    let bounds = prog_tier_bounds(count, fracs);

    // Splitting in morton order keeps neighbours together, which compresses better.
    let max_splats = MAX_TIER_SPLATS.max(count.div_ceil(usize::from(u8::MAX) - bounds.len()));
    let orders: Vec<Vec<usize>> = bounds
        .par_windows(2)
        .flat_map_iter(|range| {
            let order: Vec<usize> = morton_order_slice(&g.positions[range[0]..range[1]])
                .iter()
                .map(|&i| range[0] + i)
                .collect();
            let parts = order.len().div_ceil(max_splats);
            let part_size = order.len().div_ceil(parts);
            order
                .chunks(part_size)
                .map(<[usize]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect();
    let tiers: Vec<(usize, usize, Vec<u8>)> = orders
        .par_iter()
        .map(|order| encode_tier(g, order, rest_per, fixed_scale, flags))
        .collect();

    let num_tiers = u8::try_from(tiers.len()).unwrap();
    let body: usize = tiers.iter().map(|t| t.2.len()).sum();
    let mut out = Vec::with_capacity(HEADER_BYTES + tiers.len() * 12 + body);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.push(sh_degree.get());
    out.push(num_tiers);
    out.push(flags);
    out.push(0u8);
    for (tc, uncomp, comp) in &tiers {
        out.extend_from_slice(&(*tc as u32).to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(*uncomp as u32).to_le_bytes());
    }
    for (_, _, comp) in &tiers {
        out.extend_from_slice(comp);
    }
    out
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn progressive_round_trip() {
        let n = 300;
        let rest_per = ShDegree::new(3).rest_floats_per_gaussian();
        let g = Gaussians::new(
            (0..n).map(|i| (i as f32 / n as f32) * 2.0 - 1.0).collect(),
            (0..n)
                .map(|i| {
                    let f = i as f32 * 0.02;
                    Vec3::new(f.sin() * 4.0, f.cos() * 4.0, f * 0.05)
                })
                .collect(),
            (0..n).map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
            (0..n)
                .map(|i| Vec3::splat((i as f32 % 5.0) - 2.0))
                .collect(),
            (0..n).map(|_| Vec3::new(0.3, -0.1, 0.5)).collect(),
            ShDegree::new(3),
            (0..n * rest_per)
                .map(|i| (i as f32 * 0.001).sin())
                .collect(),
        );
        let bytes = encode_progressive(&g, None, 0.0, DEFAULT_TIER_FRACS);
        assert_eq!(&bytes[0..4], &MAGIC);
        let back = read_bytes(&bytes);
        assert_eq!(back.count(), n);
        assert_eq!(back.sh_rest.len(), n * rest_per);
        for p in &back.positions {
            assert!(p.x.is_finite());
            assert!(p.y.is_finite());
            assert!(p.z.is_finite());
        }
        for &o in &back.opacity {
            assert!(o.is_finite());
        }
    }

    fn synthetic_scene(n: usize) -> Gaussians {
        let rest_per = ShDegree::new(3).rest_floats_per_gaussian();
        Gaussians::new(
            (0..n).map(|i| (i as f32 / n as f32) * 2.0 - 1.0).collect(),
            (0..n)
                .map(|i| {
                    let f = i as f32 * 0.02;
                    Vec3::new(f.sin() * 4.0, f.cos() * 4.0, f * 0.05)
                })
                .collect(),
            (0..n).map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
            (0..n)
                .map(|i| Vec3::splat((i as f32 % 5.0) - 2.0))
                .collect(),
            (0..n).map(|_| Vec3::new(0.3, -0.1, 0.5)).collect(),
            ShDegree::new(3),
            (0..n * rest_per)
                .map(|i| (i as f32 * 0.001).sin())
                .collect(),
        )
    }

    #[test]
    fn coverage_round_trip() {
        let n = 4000;
        let g = synthetic_scene(n);
        let bytes = encode(&g, DEFAULT_TIER_FRACS, &Ordering::Coverage);
        assert_eq!(&bytes[0..4], &MAGIC);
        let back = read_bytes(&bytes);
        assert_eq!(back.count(), n);
    }

    #[test]
    fn coverage_order_deterministic() {
        let g = synthetic_scene(4000);
        assert_eq!(coverage::coverage_order(&g), coverage::coverage_order(&g));
    }

    #[test]
    fn hybrid_prefix_is_coverage_skeleton() {
        // A prefix ≤ budget must be the coverage permutation verbatim, so it
        // inherits coverage's voxel-spanning guarantee (≥1 splat from every
        // occupied voxel coverage's prefix reaches), and the whole thing is a
        // valid permutation.
        let n = 4000;
        let g = synthetic_scene(n);
        let budget = 0.25;
        let cov = coverage::coverage_order(&g);
        let hybrid = coverage::coverage_hybrid_order(&g, budget);
        let skeleton_count = (n as f32 * budget).round() as usize;
        assert_eq!(hybrid[..skeleton_count], cov[..skeleton_count]);
        let mut sorted = hybrid.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    }

    #[test]
    fn hybrid_round_trip() {
        let n = 4000;
        let g = synthetic_scene(n);
        let bytes = encode(
            &g,
            DEFAULT_TIER_FRACS,
            &Ordering::CoverageHybrid { budget: 0.33 },
        );
        assert_eq!(&bytes[0..4], &MAGIC);
        let back = read_bytes(&bytes);
        assert_eq!(back.count(), n);
    }

    #[test]
    fn coverage_first_tier_spans_voxels() {
        // Two dense clusters far apart: a pure-importance prefix that fits only
        // one cluster's worth of splats can miss the other entirely; coverage
        // ordering must surface both clusters in any non-trivial prefix.
        let n = 2000;
        let rest_per = ShDegree::new(0).rest_floats_per_gaussian();
        let positions: Vec<Vec3> = (0..n)
            .map(|i| {
                let base = if i < n / 2 {
                    Vec3::ZERO
                } else {
                    Vec3::splat(100.0)
                };
                let f = i as f32 * 0.013;
                base + Vec3::new(f.sin(), f.cos(), (f * 0.5).sin())
            })
            .collect();
        // Cluster A splats are large/bright, cluster B small/dim: importance
        // alone would rank all of A before any of B.
        let opacity: Vec<f32> = (0..n).map(|i| if i < n / 2 { 4.0 } else { -1.0 }).collect();
        let scale: Vec<Vec3> = (0..n)
            .map(|i| Vec3::splat(if i < n / 2 { 1.0 } else { -3.0 }))
            .collect();
        let g = Gaussians::new(
            opacity,
            positions,
            (0..n).map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
            scale,
            (0..n).map(|_| Vec3::ZERO).collect(),
            ShDegree::new(0),
            vec![0.0; n * rest_per],
        );
        let order = coverage::coverage_order(&g);
        let prefix = &order[..n / 10];
        assert!(prefix.iter().any(|&i| i < n / 2), "cluster A missing");
        assert!(prefix.iter().any(|&i| i >= n / 2), "cluster B missing");
    }
}
