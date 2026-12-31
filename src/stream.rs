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

use gaussamer_types::{Gaussians, ShDegree};

use crate::tier::DecompressedTier;
use crate::zstd_push::PushDecompressor;
use crate::{HEADER_BYTES, ProgHeader, ProgTier, parse_header};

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
    Header { buf: Vec<u8> },
    Tiers { index: usize, fed: usize },
    Done,
}

/// Emitted by [`TierSplitter::extend`].
pub enum TierPiece {
    /// See [`StreamEvent::Header`].
    Header(ProgHeader),
    /// The next compressed bytes of a tier, for [`TierDecompressor::push`].
    Bytes {
        index: usize,
        bytes: Vec<u8>,
        is_last: bool,
    },
}

/// Finds the tiers in a stream of network chunks without decompressing them.
///
/// Every tier is an independent ZSTD frame, so callers may hand each one to its own
/// [`TierDecompressor`] on another thread.
pub struct TierSplitter {
    state: State,
    tiers: Vec<ProgTier>,
}

impl TierSplitter {
    pub fn new() -> Self {
        Self {
            state: State::Header {
                buf: Vec::with_capacity(HEADER_BYTES),
            },
            tiers: Vec::new(),
        }
    }

    pub const fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Consumes a chunk of network bytes. Panics after the final tier's last byte.
    pub fn extend(&mut self, chunk: &[u8]) -> Vec<TierPiece> {
        let mut pieces = Vec::new();
        match &mut self.state {
            State::Header { buf } => {
                buf.extend_from_slice(chunk);
                if buf.len() < HEADER_BYTES {
                    return pieces;
                }
                let toc_end = HEADER_BYTES + buf[13] as usize * 12;
                if buf.len() < toc_end {
                    return pieces;
                }
                let header = parse_header(buf);
                let tail = buf[toc_end..].to_vec();
                self.tiers.clone_from(&header.tiers);
                self.state = State::Tiers { index: 0, fed: 0 };
                pieces.push(TierPiece::Header(header));
                self.split(&tail, &mut pieces);
            }
            State::Tiers { .. } => self.split(chunk, &mut pieces),
            State::Done => panic!("{} bytes after the final tier", chunk.len()),
        }
        pieces
    }

    fn split(&mut self, mut chunk: &[u8], pieces: &mut Vec<TierPiece>) {
        while !chunk.is_empty() {
            let State::Tiers { index, fed } = &mut self.state else {
                panic!("{} bytes after the final tier", chunk.len());
            };
            let compressed_size = self.tiers[*index].compressed_size;
            let (bytes, rest) = chunk.split_at((compressed_size - *fed).min(chunk.len()));
            assert!(!bytes.is_empty());
            chunk = rest;
            *fed += bytes.len();
            let is_last = *fed == compressed_size;
            pieces.push(TierPiece::Bytes {
                index: *index,
                bytes: bytes.to_vec(),
                is_last,
            });
            if is_last {
                *index += 1;
                *fed = 0;
                if *index == self.tiers.len() {
                    self.state = State::Done;
                }
            }
        }
    }
}

impl Default for TierSplitter {
    fn default() -> Self {
        Self::new()
    }
}

/// Decompresses one tier from the pieces a [`TierSplitter`] finds.
pub struct TierDecompressor {
    flags: u8,
    push: PushDecompressor,
    sh_degree: ShDegree,
    tier: ProgTier,
}

impl TierDecompressor {
    pub fn new(header: &ProgHeader, index: usize) -> Self {
        let tier = header.tiers[index];
        Self {
            flags: header.flags,
            push: PushDecompressor::new(tier.uncompressed_size),
            sh_degree: header.sh_degree,
            tier,
        }
    }

    pub fn push(&mut self, compressed: &[u8]) {
        self.push.push(compressed);
    }

    /// Panics unless every piece of the tier was pushed.
    pub fn finish(self) -> DecompressedTier {
        let Self {
            flags,
            push,
            sh_degree,
            tier,
        } = self;
        DecompressedTier::new(push.finish(), tier, sh_degree, flags)
    }
}

/// One-shot per-file decoder fed by network chunks, for callers with a single thread.
pub struct StreamingDecoder {
    header: Option<ProgHeader>,
    splitter: TierSplitter,
    /// The tier in progress; `None` between tiers.
    tier: Option<Box<TierDecompressor>>,
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self {
            header: None,
            splitter: TierSplitter::new(),
            tier: None,
        }
    }

    pub const fn is_done(&self) -> bool {
        self.splitter.is_done()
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
        for piece in self.splitter.extend(chunk) {
            match piece {
                TierPiece::Header(header) => {
                    self.header = Some(header.clone());
                    events.push(CompactEvent::Header(header));
                }
                TierPiece::Bytes {
                    index,
                    bytes,
                    is_last,
                } => {
                    let header = self.header.as_ref().unwrap();
                    self.tier
                        .get_or_insert_with(|| Box::new(TierDecompressor::new(header, index)))
                        .push(&bytes);
                    if is_last {
                        let tier = self.tier.take().unwrap().finish();
                        events.push(CompactEvent::TierReady { index, tier });
                    }
                }
            }
        }
        events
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
