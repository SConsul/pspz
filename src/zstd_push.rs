//! Push-based incremental ZSTD decompression for the streaming decoder.
//!
//! Both backends accept compressed bytes as they arrive so decompression
//! overlaps the network instead of serializing behind it. Native drives the
//! `zstd` crate's streaming write-decoder (compressed input is consumed on
//! push, never retained). Wasm uses `ruzstd`'s resumable
//! [`FrameDecoder::decode_from_to`], keeping only the not-yet-whole-block
//! compressed window (≤ one max block + one chunk) buffered. The ruzstd
//! backend also compiles under native `cfg(test)` so the exact wasm code
//! path is covered by `cargo test`.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct PushDecompressor {
    inner: zstd::stream::write::Decoder<'static, Vec<u8>>,
    uncompressed_size: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl PushDecompressor {
    pub(crate) fn new(uncompressed_size: usize) -> Self {
        Self {
            inner: zstd::stream::write::Decoder::new(Vec::with_capacity(uncompressed_size))
                .unwrap(),
            uncompressed_size,
        }
    }

    pub(crate) fn push(&mut self, compressed: &[u8]) {
        use std::io::Write;
        self.inner.write_all(compressed).unwrap();
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        use std::io::Write;
        self.inner.flush().unwrap();
        let out = self.inner.into_inner();
        assert_eq!(
            out.len(),
            self.uncompressed_size,
            "NGPR tier uncompressed mismatch"
        );
        out
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) type PushDecompressor = RuzstdPush;

/// `decode_from_to` only consumes whole blocks, so calling it before this
/// many bytes are buffered can spin without progress. One max block content
/// (128 KiB) + block header (3 B) + max frame header (18 B), per the ruzstd
/// docs.
#[cfg(any(test, target_arch = "wasm32"))]
const MIN_DECODE_BYTES: usize = 128 * 1024 + 3 + 18;

/// Coarse push-decode stride: hold off on `decode_from_to` until this many
/// freshly pushed compressed bytes have piled up since the last attempt.
///
/// `decode_from_to` re-scans block boundaries on every call, so decoding once
/// per 64 KiB arrival thrashes that work; batching to a large stride collapses
/// the overhead to near the buffer-then-decode cost on a fast fetch (where the
/// whole tier lands before the stride is reached, so decode happens once in
/// `finish`) while still overlapping a few times per large tier on a slow
/// network. Undersized tails always decode in `finish`.
#[cfg(any(test, target_arch = "wasm32"))]
const PUSH_DECODE_STRIDE: usize = 512 * 1024;

#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) struct RuzstdPush {
    dec: ruzstd::decoding::FrameDecoder,
    pending: Vec<u8>,
    pushed_since_step: usize,
    out: Vec<u8>,
    written: usize,
}

#[cfg(any(test, target_arch = "wasm32"))]
impl RuzstdPush {
    pub(crate) fn new(uncompressed_size: usize) -> Self {
        Self {
            dec: ruzstd::decoding::FrameDecoder::new(),
            pending: Vec::new(),
            pushed_since_step: 0,
            out: vec![0u8; uncompressed_size],
            written: 0,
        }
    }

    pub(crate) fn push(&mut self, compressed: &[u8]) {
        self.pending.extend_from_slice(compressed);
        self.pushed_since_step += compressed.len();
        if self.pending.len() >= MIN_DECODE_BYTES && self.pushed_since_step >= PUSH_DECODE_STRIDE {
            self.step();
        }
    }

    /// Decode every whole block currently buffered, dropping consumed
    /// compressed bytes and draining decoded bytes into `out`.
    fn step(&mut self) {
        self.pushed_since_step = 0;
        loop {
            let (read, wrote) = self
                .dec
                .decode_from_to(&self.pending, &mut self.out[self.written..])
                .unwrap();
            self.written += wrote;
            self.pending.drain(..read);
            if read == 0 && wrote == 0 {
                return;
            }
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.step();
        assert!(
            self.pending.is_empty(),
            "NGPR tier compressed bytes left undecoded: {}",
            self.pending.len()
        );
        assert!(self.dec.is_finished(), "ZSTD frame incomplete at tier end");
        assert_eq!(
            self.written,
            self.out.len(),
            "NGPR tier uncompressed mismatch"
        );
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i % 251) as u8 ^ (i / 977) as u8)
            .collect()
    }

    #[test]
    fn ruzstd_push_matches_original_across_chunk_sizes() {
        // Cover both the sub-threshold (whole frame decoded in `finish`)
        // and the multi-block incremental paths.
        for &len in &[10_000usize, 1_000_000] {
            let raw = synth(len);
            let compressed = spz4::zstd_compress(&raw);
            for &cs in &[1usize, 7, 64 * 1024, compressed.len()] {
                let mut push = RuzstdPush::new(raw.len());
                for chunk in compressed.chunks(cs) {
                    push.push(chunk);
                }
                assert_eq!(push.finish(), raw, "len {len} chunk {cs}");
            }
        }
    }

    #[test]
    fn native_push_matches_original() {
        let raw = synth(500_000);
        let compressed = spz4::zstd_compress(&raw);
        let mut push = PushDecompressor::new(raw.len());
        for chunk in compressed.chunks(4096) {
            push.push(chunk);
        }
        assert_eq!(push.finish(), raw);
    }
}
