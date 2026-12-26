# pspz — Progressive SPZ

Rust encoder / decoder for a **progressive / tiered** gaussian-splat file
format (wire magic `NGPR`). Splats are sorted most-significant-first and
written in geometric tiers, each tier a self-contained subset compressed as a
single ZSTD blob.

A streaming reader decodes tier-by-tier, so a small prefix (~1 % of splats)
renders a complete coarse scene and later tiers densify it — the
progressive-JPEG analog for gaussian splats. Reorder is safe: any renderer
depth-sorts every frame, and a global reorder only perturbs the (non-
commutative, no-canonical-order) composite of coincident splats — visually
equivalent, as PlayCanvas's spatial-sort SOGS demonstrates.

Built on the per-stream encodings from [`spz4`](https://github.com/SConsul/spz):
positions (24-bit fixed-point), alphas (sigmoid×255), colors and scales
(quantised u8), rotations (smallest-three quaternion, 8-bit compact), SH-rest
(u8 per coefficient). Adds byte-shuffle, Morton reorder within tiers, and
optional per-tier product quantization for SH-rest.

## Format at a glance

```text
[ Header    | 16 B — magic NGPR, version, num_points, sh_degree, num_tiers, flags ]
[ Tier TOC  | num_tiers × 12 B (count, compressed_size, uncompressed_size)         ]
[ Tier 0    | ZSTD, most important splats                                          ]
[ Tier 1    | ZSTD, next batch                                                     ]
  …
[ Tier N-1  | ZSTD, least important splats                                         ]
```

Each tier's decompressed blob is attribute-major (positions, alphas, colors,
scales, rotations, SH), byte-shuffled by attribute stride for better ZSTD
match finding.

Flags:
- `FLAG_SHUFFLE` (0x02) — attributes byte-shuffled inside each tier
- `FLAG_SPATIAL` (0x01) — tiers ordered by frustum-aware spatial score, not
  pure importance (recorded so decoders don't need to know how the file was
  authored)
- `FLAG_PQ` (0x04) — SH-rest coefficients product-quantized (adaptive per
  tier; only used when it beats raw by ≥ 10 % and the tier has ≥ 100 K splats)

## Usage

Encode from raw gaussians:

```rust
let bytes = pspz::encode(
    &gaussians,
    pspz::DEFAULT_TIER_FRACS,      // [0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0]
    &pspz::Ordering::Importance,   // or Spatial { .. } / ViewDependent { .. }
);
std::fs::write("scene.pspz", &bytes)?;
```

Eager whole-file decode:

```rust
let bytes = std::fs::read("scene.pspz")?;
let gaussians = pspz::read_bytes(&bytes);
```

Streaming decode — parse the header, then feed one tier's bytes at a time and
show each cumulative refinement:

```rust
let header = pspz::parse_header(&buf);
let mut acc = pspz::ProgAccum::with_capacity(header.num_points, header.sh_degree);
for tier in &header.tiers {
    let end = tier.file_offset + tier.compressed_size;
    read_until(&mut buf, end).await?;
    pspz::decode_tier(&buf[tier.file_offset..end], tier, header.sh_degree, header.flags, &mut acc);
    render(acc.snapshot(header.sh_degree));   // tier 0 is already a whole coarse scene
}
```

## Related

- [`spz4`](https://github.com/SConsul/spz) — the underlying Niantic SPZ v4
  codec. This crate depends on it for per-stream primitives.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.
