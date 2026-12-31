//! A decompressed tier that decodes to splats on demand.

use gaussamer_types::{Gaussians, ShDegree};

use crate::columns::TierColumns;
use crate::decode::decode_tier_range_into;
use crate::{ProgAccum, ProgTier};

/// One decompressed tier, still in the compact on-disk encoding.
pub struct DecompressedTier {
    flags: u8,
    raw: Vec<u8>,
    sh_degree: ShDegree,
    tier: ProgTier,
}

impl DecompressedTier {
    pub(crate) const fn new(raw: Vec<u8>, tier: ProgTier, sh_degree: ShDegree, flags: u8) -> Self {
        Self {
            flags,
            raw,
            sh_degree,
            tier,
        }
    }

    /// Number of splats in the tier.
    pub const fn count(&self) -> usize {
        self.tier.count
    }

    /// The quantized attributes. Requires [`crate::ProgHeader::has_columns`].
    pub fn columns(&self) -> TierColumns<'_> {
        TierColumns::new(
            &self.raw,
            self.tier.count,
            self.sh_degree.rest_floats_per_gaussian(),
            self.flags,
        )
    }

    /// Decodes the whole tier at once.
    pub fn decode(&self) -> Gaussians {
        self.decode_range(0, self.count())
    }

    /// Decodes the tier lazily, at most `max_splats` at a time, in order.
    pub fn batches(&self, max_splats: usize) -> impl Iterator<Item = Gaussians> {
        (0..self.count())
            .step_by(max_splats)
            .map(move |start| self.decode_range(start, (start + max_splats).min(self.count())))
    }

    /// Decodes the splats `start..end` of the tier.
    pub fn decode_range(&self, start: usize, end: usize) -> Gaussians {
        let mut acc = ProgAccum::with_capacity(end - start, self.sh_degree);
        decode_tier_range_into(
            &self.raw,
            &self.tier,
            self.sh_degree,
            self.flags,
            start..end,
            &mut acc,
        );
        acc.into_gaussians(self.sh_degree)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
