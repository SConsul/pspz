//! NGPR header parsing and tier decode.
//!
//! Two decode paths share one blob layout ([`tier_layout`]): the streaming
//! web path appends tier-by-tier into a growing [`ProgAccum`]; the eager
//! [`read_bytes`] preallocates the full arrays and (natively) decodes all
//! tiers in parallel into disjoint slices — no realloc, no extra peak.

use std::ops::Range;

use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use spz4::{
    FRACTIONAL_BITS, byte_unshuffle, decode_alphas_into, decode_colors_into, decode_positions_into,
    decode_rotations_compact_into, decode_rotations_into, decode_scales_into, decode_sh_into,
    decompress,
};

use crate::pq;
use crate::{FLAG_PQ, FLAG_SHUFFLE, HEADER_BYTES, MAGIC, VERSION};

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
pub struct ProgAccum {
    pub positions: Vec<Vec3>,
    pub opacity: Vec<f32>,
    pub sh_dc: Vec<Vec3>,
    pub scale: Vec<Vec3>,
    pub rotation: Vec<[f32; 4]>,
    pub sh_rest: Vec<f32>,
}

impl ProgAccum {
    /// Empty accumulators, each reserving its exact final decoded size so
    /// per-tier `extend`s never realloc-copy (keeps transient peak at ~1×).
    pub fn with_capacity(num_points: usize, sh_degree: ShDegree) -> Self {
        Self {
            positions: Vec::with_capacity(num_points),
            opacity: Vec::with_capacity(num_points),
            sh_dc: Vec::with_capacity(num_points),
            scale: Vec::with_capacity(num_points),
            rotation: Vec::with_capacity(num_points),
            sh_rest: Vec::with_capacity(num_points * sh_degree.rest_floats_per_gaussian()),
        }
    }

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

/// Byte ranges of one decompressed tier blob (attribute-major).
///
/// `sh_cb`/`sh_idx` are the PQ codebook + index ranges when `use_pq`;
/// otherwise both alias the single raw SH-rest byte range.
pub(crate) struct TierLayout {
    pub(crate) pos: Range<usize>,
    pub(crate) alpha: Range<usize>,
    pub(crate) color: Range<usize>,
    pub(crate) scale: Range<usize>,
    pub(crate) rot: Range<usize>,
    pub(crate) sh_cb: Range<usize>,
    pub(crate) sh_idx: Range<usize>,
    pub(crate) use_pq: bool,
}

pub(crate) fn tier_layout(raw_len: usize, tc: usize, rest_per: usize, flags: u8) -> TierLayout {
    let mut o = 0usize;
    let take = |o: &mut usize, n: usize| {
        let s = *o;
        *o += n;
        s..*o
    };
    let pos = take(&mut o, tc * 9);
    let alpha = take(&mut o, tc);
    let color = take(&mut o, tc * 3);
    let scale = take(&mut o, tc * 3);
    let rot = take(&mut o, tc * 4);
    let non_sh_bytes = o;
    let expected_pq = non_sh_bytes + pq::codebook_bytes(rest_per) + pq::indices_bytes(tc, rest_per);
    let use_pq = flags & FLAG_PQ != 0 && rest_per > 0 && raw_len == expected_pq;
    let (sh_cb, sh_idx) = if use_pq {
        let cb = take(&mut o, pq::codebook_bytes(rest_per));
        let idx = take(&mut o, pq::indices_bytes(tc, rest_per));
        (cb, idx)
    } else {
        let r = take(&mut o, tc * rest_per);
        (r.clone(), r)
    };
    assert_eq!(o, raw_len, "NGPR tier blob size mismatch");
    TierLayout {
        pos,
        alpha,
        color,
        scale,
        rot,
        sh_cb,
        sh_idx,
        use_pq,
    }
}

/// Decode one decompressed tier blob (attribute-major) and append its
/// splats to the accumulators. Used by the streaming web path, which
/// appends one tier at a time to a growing accum.
pub fn decode_tier_into(
    raw: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    acc: &mut ProgAccum,
) {
    decode_tier_range_into(raw, tier, sh_degree, flags, 0..tier.count, acc);
}

/// Bytes of the elements in `range` from a column of `width` byte planes, each `n` long.
fn planes(column: &[u8], n: usize, width: usize, range: &Range<usize>) -> Vec<u8> {
    assert_eq!(column.len(), n * width);
    let mut out = Vec::with_capacity(range.len() * width);
    for plane in column.chunks_exact(n) {
        out.extend_from_slice(&plane[range.clone()]);
    }
    out
}

/// Decode only the splats in `range` of a decompressed tier blob, appending them to `acc`.
///
/// Decoded splats are several times larger than the blob, so decoding a big tier in ranges
/// bounds the peak memory.
pub(crate) fn decode_tier_range_into(
    raw: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    range: Range<usize>,
    acc: &mut ProgAccum,
) {
    let n = tier.count;
    assert!(!range.is_empty() && range.end <= n, "{range:?} {n}");
    let tc = range.len();
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = 1.0 / (1u32 << FRACTIONAL_BITS) as f32;
    let TierLayout {
        pos,
        alpha,
        color,
        scale,
        rot,
        sh_cb,
        sh_idx,
        use_pq,
    } = tier_layout(raw.len(), n, rest_per, flags);

    // Grow each accumulator by this tier's splats and decode straight into
    // the freshly-appended tail (filler is immediately overwritten), so no
    // owned per-attribute Vec is materialized. Capacity reserved up front by
    // `ProgAccum::with_capacity` keeps these `resize`s from realloc-copying.
    let ProgAccum {
        positions,
        opacity,
        sh_dc,
        scale: acc_scale,
        rotation,
        sh_rest,
    } = acc;
    let pos_off = positions.len();
    let alpha_off = opacity.len();
    let color_off = sh_dc.len();
    let scale_off = acc_scale.len();
    let rot_off = rotation.len();
    let sh_off = sh_rest.len();
    positions.resize(pos_off + tc, Vec3::ZERO);
    opacity.resize(alpha_off + tc, 0.0);
    sh_dc.resize(color_off + tc, Vec3::ZERO);
    acc_scale.resize(scale_off + tc, Vec3::ZERO);
    rotation.resize(rot_off + tc, [0.0; 4]);
    sh_rest.resize(sh_off + tc * rest_per, 0.0);
    let positions = &mut positions[pos_off..];
    let opacity = &mut opacity[alpha_off..];
    let sh_dc = &mut sh_dc[color_off..];
    let scale_dst = &mut acc_scale[scale_off..];
    let rotation = &mut rotation[rot_off..];
    let sh_rest = &mut sh_rest[sh_off..];

    let elements =
        |column: Range<usize>, width: usize| &raw[column][range.start * width..range.end * width];
    decode_alphas_into(elements(alpha, 1), opacity);
    if flags & FLAG_SHUFFLE != 0 {
        let pos_us = byte_unshuffle(&planes(&raw[pos], n, 9, &range), 9);
        let color_us = byte_unshuffle(&planes(&raw[color], n, 3, &range), 3);
        let scale_us = byte_unshuffle(&planes(&raw[scale], n, 3, &range), 3);
        let rot_us = byte_unshuffle(&planes(&raw[rot], n, 4, &range), 4);
        decode_positions_into(&pos_us, positions, fixed_scale);
        decode_colors_into(&color_us, sh_dc);
        decode_scales_into(&scale_us, scale_dst);
        decode_rotations_compact_into(&rot_us, rotation);
    } else {
        decode_positions_into(elements(pos, 9), positions, fixed_scale);
        decode_colors_into(elements(color, 3), sh_dc);
        decode_scales_into(elements(scale, 3), scale_dst);
        decode_rotations_into(elements(rot, 4), rotation);
    }
    if use_pq {
        let indices = planes(&raw[sh_idx], n, pq::indices_bytes(1, rest_per), &range);
        pq::decode_sh_into(&raw[sh_cb], &indices, tc, rest_per, sh_rest);
    } else {
        decode_sh_into(elements(sh_cb, rest_per), sh_rest);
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

/// Disjoint destination sub-slices for one tier's splats, carved out of the
/// preallocated full-length arrays so tiers decode in parallel with no
/// aliasing.
struct TierDst<'a> {
    positions: &'a mut [Vec3],
    opacity: &'a mut [f32],
    sh_dc: &'a mut [Vec3],
    scale: &'a mut [Vec3],
    rotation: &'a mut [[f32; 4]],
    sh_rest: &'a mut [f32],
}

/// Decode one decompressed tier blob straight into the preallocated final
/// arrays. Unlike [`decode_tier_into`], this writes through spz4's
/// `_into` primitives so no owned per-attribute Vec is materialized —
/// keeping the eager-decode transient peak at ~1×.
fn decode_tier_into_slices(raw: &[u8], rest_per: usize, flags: u8, dst: TierDst) {
    let TierDst {
        positions,
        opacity,
        sh_dc,
        scale: scale_dst,
        rotation,
        sh_rest,
    } = dst;
    let tc = positions.len();
    let fixed_scale = 1.0 / (1u32 << FRACTIONAL_BITS) as f32;
    let TierLayout {
        pos,
        alpha,
        color,
        scale,
        rot,
        sh_cb,
        sh_idx,
        use_pq,
    } = tier_layout(raw.len(), tc, rest_per, flags);
    if flags & FLAG_SHUFFLE != 0 {
        let pos_us = byte_unshuffle(&raw[pos], 9);
        let color_us = byte_unshuffle(&raw[color], 3);
        let scale_us = byte_unshuffle(&raw[scale], 3);
        let rot_us = byte_unshuffle(&raw[rot], 4);
        decode_positions_into(&pos_us, positions, fixed_scale);
        decode_alphas_into(&raw[alpha], opacity);
        decode_colors_into(&color_us, sh_dc);
        decode_scales_into(&scale_us, scale_dst);
        decode_rotations_compact_into(&rot_us, rotation);
    } else {
        decode_positions_into(&raw[pos], positions, fixed_scale);
        decode_alphas_into(&raw[alpha], opacity);
        decode_colors_into(&raw[color], sh_dc);
        decode_scales_into(&raw[scale], scale_dst);
        decode_rotations_into(&raw[rot], rotation);
    }
    if use_pq {
        pq::decode_sh_into(&raw[sh_cb], &raw[sh_idx], tc, rest_per, sh_rest);
    } else {
        decode_sh_into(&raw[sh_cb], sh_rest);
    }
}

/// Eager full decode of an `NGPR` file (all tiers concatenated).
///
/// Preallocates the final arrays, carves one disjoint destination slice
/// per tier, then decodes tiers into them (natively in parallel). The
/// streaming web path decodes tier-by-tier via [`decode_tier`] instead.
pub fn read_bytes(bytes: &[u8]) -> Gaussians {
    let header = parse_header(bytes);
    let ProgHeader {
        flags,
        num_points,
        sh_degree,
        tiers,
    } = &header;
    let (flags, num_points, sh_degree) = (*flags, *num_points, *sh_degree);
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let total: usize = tiers.iter().map(|t| t.count).sum();
    assert_eq!(total, num_points, "NGPR tier counts != num_points");

    let mut positions = vec![Vec3::ZERO; num_points];
    let mut opacity = vec![0f32; num_points];
    let mut sh_dc = vec![Vec3::ZERO; num_points];
    let mut scale = vec![Vec3::ZERO; num_points];
    let mut rotation = vec![[0f32; 4]; num_points];
    let mut sh_rest = vec![0f32; num_points * rest_per];

    let mut dsts = Vec::with_capacity(tiers.len());
    {
        let mut p = positions.as_mut_slice();
        let mut o = opacity.as_mut_slice();
        let mut c = sh_dc.as_mut_slice();
        let mut s = scale.as_mut_slice();
        let mut r = rotation.as_mut_slice();
        let mut sh = sh_rest.as_mut_slice();
        for tier in tiers {
            let tc = tier.count;
            let (p_h, p_t) = p.split_at_mut(tc);
            let (o_h, o_t) = o.split_at_mut(tc);
            let (c_h, c_t) = c.split_at_mut(tc);
            let (s_h, s_t) = s.split_at_mut(tc);
            let (r_h, r_t) = r.split_at_mut(tc);
            let (sh_h, sh_t) = sh.split_at_mut(tc * rest_per);
            p = p_t;
            o = o_t;
            c = c_t;
            s = s_t;
            r = r_t;
            sh = sh_t;
            dsts.push(TierDst {
                positions: p_h,
                opacity: o_h,
                sh_dc: c_h,
                scale: s_h,
                rotation: r_h,
                sh_rest: sh_h,
            });
        }
        assert!(p.is_empty() && sh.is_empty(), "NGPR tier split leftover");
    }

    let decode_one = |(tier, dst): (&ProgTier, TierDst)| {
        let raw = decompress(
            &bytes[tier.file_offset..tier.file_offset + tier.compressed_size],
            tier.uncompressed_size,
        );
        decode_tier_into_slices(&raw, rest_per, flags, dst);
    };
    #[cfg(not(target_arch = "wasm32"))]
    tiers
        .par_iter()
        .zip(dsts.into_par_iter())
        .for_each(decode_one);
    #[cfg(target_arch = "wasm32")]
    tiers.iter().zip(dsts).for_each(decode_one);

    Gaussians::new(
        opacity, positions, rotation, scale, sh_dc, sh_degree, sh_rest,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_file(path: &std::path::Path) -> Gaussians {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_bytes(&mmap)
}
