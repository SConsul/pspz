//! Chunk-oriented streaming decoder for NGPR (`.pspz`).
//!
//! [`crate::decode_tier`] and [`crate::read_bytes`] need a tier's whole
//! compressed blob buffered before they touch it, so each tier's ZSTD cost
//! is paid only after its last byte lands — decompression serializes behind
//! download. [`StreamingDecoder`] instead feeds compressed bytes into a
//! per-tier streaming ZSTD decoder as they arrive, so decompression overlaps
//! the network. At each tier boundary the blob is already (mostly)
//! decompressed; the slice-decode runs and a [`StreamEvent::TierReady`] delta
//! fires — the same per-tier `Gaussians` the eager web path builds today, so
//! callers just forward deltas.

use gaussamer_types::Gaussians;

use crate::tier::DecompressedTier;
use crate::zstd_push::PushDecompressor;
use crate::{HEADER_BYTES, ProgHeader, parse_header};

/// Emitted by [`StreamingDecoder::extend`] as structure decodes.
pub enum StreamEvent {
    /// Header + tier TOC parsed; `num_points`, `sh_degree`, and every tier's
    /// compressed/uncompressed sizes are now known.
    Header(ProgHeader),
    /// One tier fully decompressed + decoded into its own splat subset.
    /// Concatenating every tier's `gaussians` in `index` order reproduces
    /// the eager [`crate::read_bytes`] result.
    TierReady { index: usize, gaussians: Gaussians },
}

/// Emitted by [`StreamingDecoder::extend_compact`] as structure decodes.
pub enum CompactEvent {
    /// See [`StreamEvent::Header`].
    Header(ProgHeader),
    /// One tier fully decompressed, for the caller to decode in batches.
    TierReady {
        index: usize,
        tier: DecompressedTier,
    },
}

enum State {
    Header {
        buf: Vec<u8>,
    },
    Streaming {
        header: ProgHeader,
        tier_idx: usize,
        tier_fed: usize,
        /// Created on the current tier's first compressed byte (sized from
        /// its TOC entry); `None` between tiers.
        decomp: Option<Box<PushDecompressor>>,
    },
    Done,
}

/// One-shot per-file decoder fed by network chunks. Not `Send` — designed to
/// live on the thread that drives `fetch()` reads.
pub struct StreamingDecoder {
    state: State,
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self {
            state: State::Header {
                buf: Vec::with_capacity(HEADER_BYTES),
            },
        }
    }

    pub const fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Consume a chunk of network bytes. Returns every event that fired
    /// during this call; an empty vec means "more bytes needed". Calls after
    /// the final tier landed panic — the file is over.
    pub fn extend(&mut self, chunk: &[u8]) -> Vec<StreamEvent> {
        self.extend_compact(chunk)
            .into_iter()
            .map(|event| match event {
                CompactEvent::Header(header) => StreamEvent::Header(header),
                CompactEvent::TierReady { index, tier } => StreamEvent::TierReady {
                    index,
                    gaussians: tier.decode(),
                },
            })
            .collect()
    }

    /// Like [`Self::extend`], but leaves each tier in its compact form.
    ///
    /// Decoded splats take several times the memory, so decoding a tier with
    /// [`DecompressedTier::batches`] keeps the peak low for large scenes.
    pub fn extend_compact(&mut self, chunk: &[u8]) -> Vec<CompactEvent> {
        let mut events = Vec::new();
        // Header phase: accumulate until the full header + TOC parses, then
        // stream whatever bytes of the first tier this chunk already carries.
        let tail: Option<Vec<u8>> = match &mut self.state {
            State::Header { buf } => {
                buf.extend_from_slice(chunk);
                if buf.len() < HEADER_BYTES {
                    return events;
                }
                let toc_end = HEADER_BYTES + buf[13] as usize * 12;
                if buf.len() < toc_end {
                    return events;
                }
                let header = parse_header(buf);
                let tail = buf[toc_end..].to_vec();
                events.push(CompactEvent::Header(header.clone()));
                self.state = State::Streaming {
                    header,
                    tier_idx: 0,
                    tier_fed: 0,
                    decomp: None,
                };
                Some(tail)
            }
            State::Streaming { .. } => None,
            State::Done => panic!("StreamingDecoder::extend called after final tier"),
        };
        match tail {
            Some(t) => self.feed_tiers(&t, &mut events),
            None => self.feed_tiers(chunk, &mut events),
        }
        events
    }

    fn feed_tiers(&mut self, mut chunk: &[u8], events: &mut Vec<CompactEvent>) {
        while !chunk.is_empty() {
            let finished = match &mut self.state {
                State::Streaming {
                    header,
                    tier_idx,
                    tier_fed,
                    decomp,
                } => {
                    let tier = header.tiers[*tier_idx];
                    let sh_degree = header.sh_degree;
                    let flags = header.flags;
                    let n_tiers = header.tiers.len();
                    let take = (tier.compressed_size - *tier_fed).min(chunk.len());
                    assert!(take > 0, "streaming decoder stalled");
                    decomp
                        .get_or_insert_with(|| {
                            Box::new(PushDecompressor::new(tier.uncompressed_size))
                        })
                        .push(&chunk[..take]);
                    *tier_fed += take;
                    chunk = &chunk[take..];
                    if *tier_fed < tier.compressed_size {
                        continue;
                    }
                    let raw = decomp.take().unwrap().finish();
                    events.push(CompactEvent::TierReady {
                        index: *tier_idx,
                        tier: DecompressedTier::new(raw, tier, sh_degree, flags),
                    });
                    *tier_idx += 1;
                    *tier_fed = 0;
                    *tier_idx == n_tiers
                }
                State::Done => panic!("StreamingDecoder::extend fed bytes after final tier"),
                State::Header { .. } => unreachable!("feed_tiers before header parsed"),
            };
            if finished {
                self.state = State::Done;
            }
        }
    }
}

impl Default for StreamingDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use gaussamer_types::{Gaussians, ShDegree};
    use glam::Vec3;

    use super::*;
    use crate::{DEFAULT_TIER_FRACS, Ordering, encode, read_bytes};

    fn synth_bytes(n: usize) -> Vec<u8> {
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
        encode(&g, DEFAULT_TIER_FRACS, &Ordering::Importance)
    }

    fn checksum(g: &Gaussians) -> u64 {
        let mut sum = 0u64;
        for p in &g.positions {
            sum = sum.wrapping_add(p.x.to_bits() as u64);
            sum = sum.wrapping_add(p.y.to_bits() as u64);
            sum = sum.wrapping_add(p.z.to_bits() as u64);
        }
        for &o in &g.opacity {
            sum = sum.wrapping_add(o.to_bits() as u64);
        }
        for &c in &g.sh_rest {
            sum = sum.wrapping_add(c.to_bits() as u64);
        }
        sum
    }

    /// Feed `bytes` through the decoder in fixed-size chunks and concatenate
    /// every `TierReady` delta into one checksum.
    fn drain(bytes: &[u8], chunk_size: usize) -> (u64, usize, usize) {
        let mut dec = StreamingDecoder::new();
        let mut sum = 0u64;
        let mut tiers = 0usize;
        let mut cursor = 0;
        while cursor < bytes.len() {
            let end = (cursor + chunk_size).min(bytes.len());
            for ev in dec.extend(&bytes[cursor..end]) {
                if let StreamEvent::TierReady { index, gaussians } = ev {
                    assert_eq!(index, tiers, "tiers out of order");
                    tiers += 1;
                    sum = sum.wrapping_add(checksum(&gaussians));
                }
            }
            cursor = end;
        }
        assert!(dec.is_done(), "stream not done after full file");
        (sum, tiers, cursor)
    }

    #[test]
    fn streaming_matches_eager_across_chunk_sizes() {
        let bytes = synth_bytes(4000);
        let eager = read_bytes(&bytes);
        let want = checksum(&eager);
        // Concatenated per-tier checksum must equal the whole-file checksum
        // (tiers partition the splats in order), independent of how the
        // network sliced the byte stream — 1-byte / 7-byte torture through
        // whole-file chunks.
        for &cs in &[1usize, 7, 64, 4096, 65536, bytes.len()] {
            let (got, tiers, consumed) = drain(&bytes, cs);
            assert_eq!(consumed, bytes.len(), "chunk {cs}: not fully consumed");
            assert!(tiers > 1, "chunk {cs}: expected multiple tiers");
            assert_eq!(got, want, "chunk {cs}: streamed checksum != eager");
        }
    }
}
