use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

use crate::{
    CompactEvent, DEFAULT_TIER_FRACS, FLAG_PQ, FLAG_SHUFFLE, SH_CENTROIDS, SH_SUBSPACE_DIM,
    ShColumns, StreamingDecoder, read_bytes, write_progressive_tiers,
};

fn scene(n: usize, sh_degree: ShDegree) -> Gaussians {
    let wave = |i: usize, k: f32| (i as f32 * k).sin();
    Gaussians::new(
        (0..n).map(|i| wave(i, 0.3)).collect(),
        (0..n)
            .map(|i| Vec3::new(wave(i, 0.7), wave(i, 0.11), wave(i, 0.05)) * 4.0)
            .collect(),
        (0..n)
            .map(|i| {
                let a = i as f32 * 0.01;
                [a.cos(), a.sin(), 0.0, 0.0]
            })
            .collect(),
        (0..n)
            .map(|i| Vec3::new(wave(i, 0.2), wave(i, 0.4), -1.0))
            .collect(),
        (0..n).map(|i| Vec3::splat(wave(i, 0.9))).collect(),
        sh_degree,
        (0..n * sh_degree.rest_floats_per_gaussian())
            .map(|i| wave(i % 97, 0.13))
            .collect(),
    )
}

/// Smooth coefficients compress best without a codebook.
fn add_sh_noise(scene: &mut Gaussians) {
    let mut state = 1u32;
    for c in &mut scene.sh_rest {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *c = (state >> 16) as f32 / 65_536.0 - 0.5;
    }
}

fn assert_batches_match_eager(scene: &Gaussians, fracs: &[f32], flags: u8, batch: usize) {
    let sh_degree = scene.sh_degree;
    let bytes = write_progressive_tiers(scene, fracs, flags);
    let want = read_bytes(&bytes);
    let mut start = 0;
    for event in StreamingDecoder::new().extend_compact(&bytes) {
        match event {
            CompactEvent::Header(_) => {}
            CompactEvent::TierReady { index: _, tier } => {
                let first = start;
                for got in tier.batches(batch) {
                    let end = start + got.count();
                    let rest = sh_degree.rest_floats_per_gaussian();
                    assert!(got.count() <= batch);
                    assert_eq!(got.positions, want.positions[start..end]);
                    assert_eq!(got.opacity, want.opacity[start..end]);
                    assert_eq!(got.sh_dc, want.sh_dc[start..end]);
                    assert_eq!(got.scale, want.scale[start..end]);
                    assert_eq!(got.rotation, want.rotation[start..end]);
                    assert_eq!(got.sh_rest, want.sh_rest[start * rest..end * rest]);
                    start = end;
                }
                assert_eq!(start - first, tier.count());
            }
        }
    }
    assert_eq!(start, want.count());
}

#[test]
fn batches_match_eager_decode() {
    for flags in [0, FLAG_SHUFFLE, FLAG_SHUFFLE | FLAG_PQ] {
        for degree in [0, 3] {
            for batch in [1, 7, 320, 100_000] {
                let scene = scene(4000, ShDegree::new(degree));
                assert_batches_match_eager(&scene, DEFAULT_TIER_FRACS, flags, batch);
            }
        }
    }
}

#[test]
fn batches_match_eager_decode_with_codebook() {
    let mut scene = scene(100_000, ShDegree::new(3));
    add_sh_noise(&mut scene);
    let flags = FLAG_SHUFFLE | FLAG_PQ;
    let bytes = write_progressive_tiers(&scene, &[1.0], flags);
    let uncompressed = crate::parse_header(&bytes).tiers[0].uncompressed_size;
    assert!(uncompressed < 100_000 * 45, "{uncompressed}");
    assert_batches_match_eager(&scene, &[1.0], flags, 30_000);
}

#[test]
fn columns_match_decoded_splats() {
    let mut scene = scene(110_000, ShDegree::new(3));
    add_sh_noise(&mut scene);
    let mut codebook_tiers = 0;
    for event in StreamingDecoder::new().extend_compact(&write_progressive_tiers(
        &scene,
        &[0.05, 1.0],
        FLAG_SHUFFLE | FLAG_PQ,
    )) {
        let CompactEvent::TierReady { index: _, tier } = event else {
            continue;
        };
        let columns = tier.columns();
        let decoded = tier.decode();
        codebook_tiers += usize::from(matches!(columns.sh, ShColumns::Codebook { .. }));
        for i in (0..tier.count()).step_by(97) {
            assert_eq!(columns.position(i), decoded.positions[i]);
            let scale = columns.scale.map(|plane| f32::from(plane[i]) / 16.0 - 10.0);
            assert_eq!(Vec3::from(scale), decoded.scale[i]);
            for k in 0..45 {
                let byte = match columns.sh {
                    ShColumns::Codebook { codebook, indices } => {
                        let subspace = k / SH_SUBSPACE_DIM;
                        let centroid = subspace * SH_CENTROIDS + usize::from(indices[subspace][i]);
                        codebook[centroid * SH_SUBSPACE_DIM + k % SH_SUBSPACE_DIM]
                    }
                    ShColumns::Rows(rows) => rows[i * 45 + k],
                };
                assert_eq!(spz4::dequant_sh(byte), decoded.sh_rest[i * 45 + k]);
            }
        }
    }
    assert_eq!(codebook_tiers, 1);
}
