//! Wall-clock streaming-decode benchmark for an NGPR (`.pspz`) file.
//!
//! Feeds tiers one at a time into a single persistent [`ProgAccum`] the way
//! the web viewer drives [`pspz::decode_tier`], timing each tier's decode and
//! the total. Reports the median total over 3 in-process runs plus the same
//! determinism checksum as `bench_decode` (must match the eager path).

use std::time::Instant;

use gaussamer_types::Gaussians;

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 2, "usage: bench_stream <path.pspz>");
    let file = std::fs::File::open(&args[1]).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let bytes: &[u8] = &mmap;

    let header = pspz::parse_header(bytes);
    let sh_degree = header.sh_degree;
    let num_points = header.num_points;
    let flags = header.flags;
    let tiers = &header.tiers;

    let mut totals = Vec::with_capacity(3);
    let mut checksums = Vec::with_capacity(3);
    let mut per_tier_last = Vec::with_capacity(tiers.len());
    let mut count = 0;
    for run in 0..3 {
        let mut acc = pspz::ProgAccum::with_capacity(num_points, sh_degree);
        let mut per_tier = Vec::with_capacity(tiers.len());
        let t_total = Instant::now();
        for tier in tiers {
            let t = Instant::now();
            pspz::decode_tier(
                &bytes[tier.file_offset..tier.file_offset + tier.compressed_size],
                tier,
                sh_degree,
                flags,
                &mut acc,
            );
            per_tier.push(t.elapsed().as_secs_f64() * 1e3);
        }
        totals.push(t_total.elapsed().as_secs_f64() * 1e3);
        let g = acc.into_gaussians(sh_degree);
        checksums.push(checksum(&g));
        count = g.count();
        if run == 2 {
            per_tier_last = per_tier;
        }
    }
    for &c in &checksums {
        assert_eq!(c, checksums[0], "decode not deterministic across runs");
    }
    totals.sort_by(f64::total_cmp);
    let median = totals[totals.len() / 2];
    println!("splats={count} tiers={}", tiers.len());
    for (i, (t, ms)) in tiers.iter().zip(&per_tier_last).enumerate() {
        println!("  tier{i}: count={} decode_ms={ms:.2}", t.count);
    }
    println!(
        "total_ms_median={median:.2} checksum={:#018x} totals_ms={totals:.2?}",
        checksums[0]
    );
}
