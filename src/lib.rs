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

mod pq;

use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;
use spz4::{
    FRACTIONAL_BITS, byte_unshuffle, decode_alphas, decode_colors, decode_positions,
    decode_rotations, decode_rotations_compact, decode_scales, decode_sh, decompress,
};
#[cfg(not(target_arch = "wasm32"))]
use spz4::{
    byte_shuffle, encode_alphas, encode_colors, encode_positions, encode_rotations_compact,
    encode_scales, encode_sh, morton_order_slice, sparsify_sh, zstd_compress,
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

/// One tier's TOC entry: splat count + compressed/uncompressed byte sizes,
/// plus the file offset of its compressed blob.
#[derive(Clone, Copy, Debug)]
pub struct ProgTier {
    pub count: usize,
    pub file_offset: usize,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
}

/// Parsed `NGPR` header + tier TOC.
#[derive(Clone, Debug)]
pub struct ProgHeader {
    pub flags: u8,
    pub num_points: usize,
    pub sh_degree: ShDegree,
    pub tiers: Vec<ProgTier>,
}

/// Growing per-attribute accumulators for progressive decode.
#[derive(Default)]
pub struct ProgAccum {
    pub positions: Vec<Vec3>,
    pub opacity: Vec<f32>,
    pub sh_dc: Vec<Vec3>,
    pub scale: Vec<Vec3>,
    pub rotation: Vec<[f32; 4]>,
    pub sh_rest: Vec<f32>,
}

impl ProgAccum {
    /// Clone the splats decoded so far into a renderer-shaped
    /// [`Gaussians`], leaving the accumulator to keep growing as later
    /// tiers arrive. Used by the streaming path to push each cumulative
    /// refinement to the viewer.
    pub fn snapshot(&self, sh_degree: ShDegree) -> Gaussians {
        Gaussians::new(
            self.opacity.clone(),
            self.positions.clone(),
            self.rotation.clone(),
            self.scale.clone(),
            self.sh_dc.clone(),
            sh_degree,
            self.sh_rest.clone(),
        )
    }

    pub fn into_gaussians(self, sh_degree: ShDegree) -> Gaussians {
        Gaussians::new(
            self.opacity,
            self.positions,
            self.rotation,
            self.scale,
            self.sh_dc,
            sh_degree,
            self.sh_rest,
        )
    }
}

pub fn parse_header(bytes: &[u8]) -> ProgHeader {
    assert!(bytes.len() >= HEADER_BYTES, "NGPR header truncated");
    assert_eq!(&bytes[0..4], &MAGIC, "NGPR magic mismatch");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, VERSION, "only NGPR v1 supported");
    let num_points = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree = ShDegree::new(bytes[12]);
    let num_tiers = bytes[13] as usize;
    let flags = bytes[14];
    let toc_len = num_tiers * 12;
    assert!(bytes.len() >= HEADER_BYTES + toc_len, "NGPR TOC truncated");
    let mut tiers = Vec::with_capacity(num_tiers);
    let mut cursor = HEADER_BYTES + toc_len;
    for i in 0..num_tiers {
        let o = HEADER_BYTES + i * 12;
        let count = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let comp = u32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap()) as usize;
        let uncomp = u32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap()) as usize;
        tiers.push(ProgTier {
            count,
            file_offset: cursor,
            compressed_size: comp,
            uncompressed_size: uncomp,
        });
        cursor += comp;
    }
    ProgHeader {
        flags,
        num_points,
        sh_degree,
        tiers,
    }
}

/// Decode one decompressed tier blob (attribute-major) and append its
/// splats to the accumulators. Shared by the eager reader and the
/// streaming web path.
pub fn decode_tier_into(
    raw: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    acc: &mut ProgAccum,
) {
    let tc = tier.count;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = 1.0 / (1u32 << FRACTIONAL_BITS) as f32;
    let (mut o, take) = (0usize, |o: &mut usize, n: usize| {
        let s = *o;
        *o += n;
        s..*o
    });
    let pos = take(&mut o, tc * 9);
    let alpha = take(&mut o, tc);
    let color = take(&mut o, tc * 3);
    let scale = take(&mut o, tc * 3);
    let rot = take(&mut o, tc * 4);
    let non_sh_bytes = o;
    let expected_pq = non_sh_bytes + pq::codebook_bytes(rest_per) + pq::indices_bytes(tc, rest_per);
    let use_pq = flags & FLAG_PQ != 0 && rest_per > 0 && raw.len() == expected_pq;
    let sh = if use_pq {
        let cb = take(&mut o, pq::codebook_bytes(rest_per));
        let idx = take(&mut o, pq::indices_bytes(tc, rest_per));
        (cb, idx)
    } else {
        let r = take(&mut o, tc * rest_per);
        (r.clone(), r)
    };
    assert_eq!(o, raw.len(), "NGPR tier blob size mismatch");
    if flags & FLAG_SHUFFLE != 0 {
        let pos_us = byte_unshuffle(&raw[pos], 9);
        let color_us = byte_unshuffle(&raw[color], 3);
        let scale_us = byte_unshuffle(&raw[scale], 3);
        let rot_us = byte_unshuffle(&raw[rot], 4);
        acc.positions
            .extend(decode_positions(&pos_us, tc, fixed_scale));
        acc.opacity.extend(decode_alphas(&raw[alpha], tc));
        acc.sh_dc.extend(decode_colors(&color_us, tc));
        acc.scale.extend(decode_scales(&scale_us, tc));
        acc.rotation.extend(decode_rotations_compact(&rot_us, tc));
    } else {
        acc.positions
            .extend(decode_positions(&raw[pos], tc, fixed_scale));
        acc.opacity.extend(decode_alphas(&raw[alpha], tc));
        acc.sh_dc.extend(decode_colors(&raw[color], tc));
        acc.scale.extend(decode_scales(&raw[scale], tc));
        acc.rotation.extend(decode_rotations(&raw[rot], tc));
    }
    if use_pq {
        let sh_bytes = pq::decode(&raw[sh.0], &raw[sh.1], tc, rest_per);
        acc.sh_rest.extend(decode_sh(&sh_bytes, tc, rest_per));
    } else {
        acc.sh_rest.extend(decode_sh(&raw[sh.0], tc, rest_per));
    }
}

/// Decompress one tier's compressed blob and append its splats to `acc`.
/// The streaming web path calls this once per tier as bytes arrive,
/// pushing the growing `acc` to the viewer between calls.
pub fn decode_tier(
    compressed: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    acc: &mut ProgAccum,
) {
    let raw = decompress(compressed, tier.uncompressed_size);
    decode_tier_into(&raw, tier, sh_degree, flags, acc);
}

/// Eager full decode of an `NGPR` file (all tiers concatenated). Native
/// + wasm; the streaming web path decodes tier-by-tier instead.
pub fn read_bytes(bytes: &[u8]) -> Gaussians {
    let header = parse_header(bytes);
    let mut acc = ProgAccum::default();
    for tier in &header.tiers {
        let raw = decompress(
            &bytes[tier.file_offset..tier.file_offset + tier.compressed_size],
            tier.uncompressed_size,
        );
        decode_tier_into(&raw, tier, header.sh_degree, header.flags, &mut acc);
    }
    assert_eq!(
        acc.positions.len(),
        header.num_points,
        "NGPR count mismatch"
    );
    acc.into_gaussians(header.sh_degree)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_file(path: &std::path::Path) -> Gaussians {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_bytes(&mmap)
}

// ---------------------------------------------------------------------------
// Encoder path — native-only. The `to_pspz` CLI + tests are the only
// callers; the web viewer decodes but never encodes.
// ---------------------------------------------------------------------------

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
        let p = 1.0 / (1.0 + (-g.opacity[i]).exp());
        let s = g.scale[i];
        let min_scale = s.x.min(s.y).min(s.z);
        let base = p.ln() + s.x + s.y + s.z - min_scale;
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
    let base_score = |i: usize| -> f32 {
        let p = 1.0 / (1.0 + (-g.opacity[i]).exp());
        let s = g.scale[i];
        let min_scale = s.x.min(s.y).min(s.z);
        p.ln() + s.x + s.y + s.z - min_scale
    };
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

#[cfg(not(target_arch = "wasm32"))]
fn write_progressive_tiers(g: &Gaussians, fracs: &[f32], flags: u8) -> Vec<u8> {
    let count = g.count();
    let sh_degree = g.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = (1u32 << FRACTIONAL_BITS) as f32;
    let bounds = prog_tier_bounds(count, fracs);

    let mut tiers: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    for w in bounds.windows(2) {
        let (s, e) = (w[0], w[1]);
        let morton = morton_order_slice(&g.positions[s..e]);
        let positions: Vec<Vec3> = morton.iter().map(|&i| g.positions[s + i]).collect();
        let opacity: Vec<f32> = morton.iter().map(|&i| g.opacity[s + i]).collect();
        let sh_dc: Vec<Vec3> = morton.iter().map(|&i| g.sh_dc[s + i]).collect();
        let scale: Vec<Vec3> = morton.iter().map(|&i| g.scale[s + i]).collect();
        let rotation: Vec<[f32; 4]> = morton.iter().map(|&i| g.rotation[s + i]).collect();
        let sh_tier: Vec<f32> = morton
            .iter()
            .flat_map(|&i| {
                let base = (s + i) * rest_per;
                g.sh_rest[base..base + rest_per].iter().copied()
            })
            .collect();
        let sh_sparse = sparsify_sh(&sh_tier);
        let sh_encoded = encode_sh(&sh_sparse);
        let mut non_sh = Vec::new();
        non_sh.extend_from_slice(&byte_shuffle(&encode_positions(&positions, fixed_scale), 9));
        non_sh.extend_from_slice(&encode_alphas(&opacity));
        non_sh.extend_from_slice(&byte_shuffle(&encode_colors(&sh_dc), 3));
        non_sh.extend_from_slice(&byte_shuffle(&encode_scales(&scale), 3));
        non_sh.extend_from_slice(&byte_shuffle(&encode_rotations_compact(&rotation), 4));
        let tier_count = e - s;
        let try_pq = flags & FLAG_PQ != 0 && tier_count >= 100_000;
        let (uncomp_len, comp) = if try_pq {
            let (codebook, indices) = pq::encode(&sh_encoded, rest_per);
            let mut raw_pq = non_sh.clone();
            raw_pq.extend_from_slice(&codebook);
            raw_pq.extend_from_slice(&indices);
            let comp_pq = zstd_compress(&raw_pq);

            let mut raw_plain = non_sh;
            raw_plain.extend_from_slice(&sh_encoded);
            let comp_plain = zstd_compress(&raw_plain);

            if comp_pq.len() * 10 < comp_plain.len() * 9 {
                (raw_pq.len(), comp_pq)
            } else {
                (raw_plain.len(), comp_plain)
            }
        } else {
            non_sh.extend_from_slice(&sh_encoded);
            let comp = zstd_compress(&non_sh);
            (non_sh.len(), comp)
        };
        tiers.push((e - s, uncomp_len, comp));
    }

    let num_tiers = tiers.len() as u8;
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
}
