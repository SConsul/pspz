//! Grid-stratified importance ordering (importance-weighted stratified
//! sampling).
//!
//! Pure per-splat importance ([`super::raw_importance`]) ranks each splat by
//! its own opacity × footprint. A large surface built from many small splats
//! (photogrammetric ground) scores uniformly low, so a `K<N` importance
//! prefix drops the whole region as a coherent hole. This module voxelizes the
//! scene, ranks splats *within* each occupied voxel, and orders globally by the
//! fractional within-voxel rank: every occupied voxel's best splat gets
//! fraction 0, so the first tier is a spatially-uniform coverage skeleton, and
//! dense voxels (finer rank spacing) still earn proportionally more early
//! slots than sparse ones.

use std::collections::{HashMap, HashSet};

use gaussamer_types::Gaussians;
use glam::Vec3;

/// Target mean population of an *occupied* voxel. Drives grid resolution: too
/// coarse and the skeleton is too sparse; too fine and every splat is alone in
/// its voxel, degenerating back to pure importance. Scenes are ~2D surfaces in
/// a 3D bbox, so occupied cells are a small fraction of total cells — the grid
/// is refined against measured occupancy, not a fixed cell budget.
const TARGET_SPLATS_PER_VOXEL: f32 = 40.0;

fn bbox(positions: &[Vec3]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &p in positions {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    assert!(lo.is_finite() && hi.is_finite());
    (lo, hi)
}

fn dims_from_k(k: f32, extent: Vec3) -> [u32; 3] {
    [
        (k * extent.x).round().max(1.0) as u32,
        (k * extent.y).round().max(1.0) as u32,
        (k * extent.z).round().max(1.0) as u32,
    ]
}

fn voxel_index(p: Vec3, bmin: Vec3, inv: Vec3, dims: [u32; 3]) -> u64 {
    let c = ((p - bmin) * inv).floor();
    let cx = (c.x as i64).clamp(0, dims[0] as i64 - 1) as u64;
    let cy = (c.y as i64).clamp(0, dims[1] as i64 - 1) as u64;
    let cz = (c.z as i64).clamp(0, dims[2] as i64 - 1) as u64;
    (cz * dims[1] as u64 + cy) * dims[0] as u64 + cx
}

fn count_occupied(positions: &[Vec3], bmin: Vec3, extent: Vec3, dims: [u32; 3]) -> usize {
    let inv = Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) / extent;
    positions
        .iter()
        .map(|&p| voxel_index(p, bmin, inv, dims))
        .collect::<HashSet<u64>>()
        .len()
}

/// Cells per axis, proportional to bbox extent, refined so occupied voxels
/// hold ~[`TARGET_SPLATS_PER_VOXEL`] splats on average.
///
/// Because splats lie on a near-2D manifold, occupied-cell count grows ~as the
/// square of the linear resolution while `n / occupied` shrinks accordingly;
/// each step rescales the linear resolution `k` by `sqrt(avg / target)`.
fn grid_dims(positions: &[Vec3], bmin: Vec3, extent: Vec3, n: usize) -> [u32; 3] {
    let vol = extent.x * extent.y * extent.z;
    assert!(vol > 0.0);
    let mut k = (n as f32 / TARGET_SPLATS_PER_VOXEL / vol).cbrt();
    let mut dims = dims_from_k(k, extent);
    for _ in 0..8 {
        let avg = n as f32 / count_occupied(positions, bmin, extent, dims) as f32;
        if (30.0..=80.0).contains(&avg) {
            break;
        }
        k *= (avg / TARGET_SPLATS_PER_VOXEL).sqrt();
        dims = dims_from_k(k, extent);
    }
    dims
}

/// Ascending permutation by fractional within-voxel importance rank.
///
/// Deterministic: within-voxel order and the global order are both fully
/// tie-broken by splat index, so the same input yields the same permutation
/// regardless of hash-map iteration order.
pub(super) fn coverage_order(g: &Gaussians) -> Vec<usize> {
    let n = g.count();
    assert!(n > 0);
    let (bmin, bmax) = bbox(&g.positions);
    let extent = (bmax - bmin).max(Vec3::splat(1e-6));
    let dims = grid_dims(&g.positions, bmin, extent, n);
    let inv = Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) / extent;

    let imp: Vec<f32> = (0..n).map(|i| super::raw_importance(g, i)).collect();

    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &position) in g.positions.iter().enumerate() {
        buckets
            .entry(voxel_index(position, bmin, inv, dims))
            .or_default()
            .push(i);
    }

    let mut frac_rank = vec![0f32; n];
    for splats in buckets.values_mut() {
        splats.sort_unstable_by(|&a, &b| imp[b].total_cmp(&imp[a]).then(a.cmp(&b)));
        let count = splats.len() as f32;
        for (rank, &i) in splats.iter().enumerate() {
            frac_rank[i] = rank as f32 / count;
        }
    }

    let cells = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
    eprintln!(
        "coverage: grid {dims:?} ({cells} cells), {} occupied, {:.1} splats/occupied voxel",
        buckets.len(),
        n as f32 / buckets.len() as f32,
    );

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        frac_rank[a]
            .total_cmp(&frac_rank[b])
            .then(imp[b].total_cmp(&imp[a]))
            .then(a.cmp(&b))
    });
    order
}

/// Coverage skeleton for the first `budget` fraction, plain importance tail.
///
/// Pure [`coverage_order`] keeps a spatially-uniform skeleton at every prefix,
/// which avoids a coherent prefix hole but defers dense-region fine detail into
/// the tail — so large prefixes lose PSNR to plain importance. This splices the
/// two: the first `round(budget · N)` splats are the coverage permutation (the
/// most spatially-representative fraction, in coverage order), and the tail is
/// the remaining splats by descending [`super::raw_importance`]. A prefix
/// ≤ `budget` is therefore identical to coverage's (no hole); by 100 % the
/// importance-ordered tail restores the dense detail coverage alone defers.
pub(super) fn coverage_hybrid_order(g: &Gaussians, budget: f32) -> Vec<usize> {
    let n = g.count();
    assert!(n > 0);
    assert!((0.0..=1.0).contains(&budget));
    let cov = coverage_order(g);
    let skeleton_count = ((n as f32 * budget).round() as usize).min(n);

    let mut in_skeleton = vec![false; n];
    for &i in &cov[..skeleton_count] {
        in_skeleton[i] = true;
    }
    let imp: Vec<f32> = (0..n).map(|i| super::raw_importance(g, i)).collect();
    let mut order = cov[..skeleton_count].to_vec();
    let mut tail: Vec<usize> = (0..n).filter(|&i| !in_skeleton[i]).collect();
    tail.sort_unstable_by(|&a, &b| imp[b].total_cmp(&imp[a]).then(a.cmp(&b)));
    order.extend(tail);
    order
}
