//! Borrowed views of a tier's quantized attributes.

use glam::Vec3;
use spz4::FRACTIONAL_BITS;

use crate::decode::{TierLayout, tier_layout};
use crate::{FLAG_SHUFFLE, ProgHeader, pq};

/// Number of codebook subspaces, and of index bytes per splat, at SH degree 3.
pub const SH_SUBSPACES: usize = 9;
/// Coefficients per centroid.
pub const SH_SUBSPACE_DIM: usize = pq::SUBSPACE_DIM;
/// Centroids per subspace.
pub const SH_CENTROIDS: usize = pq::NUM_CENTROIDS;

/// One byte plane per component, each with one byte per splat.
pub type Planes<'a, const N: usize> = [&'a [u8]; N];

/// SH-rest coefficients as `(byte - 128) / 128`, all of red first, then green and blue.
pub enum ShColumns<'a> {
    /// `codebook` holds [`SH_CENTROIDS`] centroids for each subspace in turn.
    Codebook {
        codebook: &'a [u8],
        indices: Planes<'a, SH_SUBSPACES>,
    },
    /// The coefficients of each splat in turn.
    Rows(&'a [u8]),
}

/// See `spz4`'s `decode_*` functions for the encodings.
pub struct TierColumns<'a> {
    pub alpha: &'a [u8],
    pub color: Planes<'a, 3>,
    position: Planes<'a, 9>,
    /// Index of the largest component, then the other three as i8.
    pub rotation: Planes<'a, 4>,
    pub scale: Planes<'a, 3>,
    pub sh: ShColumns<'a>,
}

impl ProgHeader {
    /// Whether tiers have the layout of [`TierColumns`]. Older encoders interleave the bytes.
    pub const fn has_columns(&self) -> bool {
        self.flags & FLAG_SHUFFLE != 0 && matches!(self.sh_degree.get(), 0 | 3)
    }

    /// Whether the tier stores its SH as [`ShColumns::Codebook`].
    pub fn has_codebook(&self, tier: usize) -> bool {
        let tier = &self.tiers[tier];
        tier_layout(
            tier.uncompressed_size,
            tier.count,
            self.sh_degree.rest_floats_per_gaussian(),
            self.flags,
        )
        .use_pq
    }
}

fn planes<const N: usize>(column: &[u8]) -> Planes<'_, N> {
    let count = column.len() / N;
    assert_eq!(column.len(), count * N);
    std::array::from_fn(|i| &column[i * count..(i + 1) * count])
}

impl<'a> TierColumns<'a> {
    pub(crate) fn new(raw: &'a [u8], count: usize, rest_per: usize, flags: u8) -> Self {
        assert_ne!(flags & FLAG_SHUFFLE, 0);
        let TierLayout {
            pos,
            alpha,
            color,
            scale,
            rot,
            sh_cb,
            sh_idx,
            use_pq,
        } = tier_layout(raw.len(), count, rest_per, flags);
        Self {
            alpha: &raw[alpha],
            color: planes(&raw[color]),
            position: planes(&raw[pos]),
            rotation: planes(&raw[rot]),
            scale: planes(&raw[scale]),
            sh: if use_pq {
                ShColumns::Codebook {
                    codebook: &raw[sh_cb],
                    indices: planes(&raw[sh_idx]),
                }
            } else {
                ShColumns::Rows(&raw[sh_cb])
            },
        }
    }

    pub fn position(&self, splat: usize) -> Vec3 {
        const SCALE: f32 = 1.0 / (1u32 << FRACTIONAL_BITS) as f32;
        let axis = |first: usize| {
            let byte = |i: usize| self.position[first + i][splat];
            // The three bytes sit on top so that the shift extends the sign.
            (i32::from_le_bytes([0, byte(0), byte(1), byte(2)]) >> 8) as f32 * SCALE
        };
        Vec3::new(axis(0), axis(3), axis(6))
    }
}
