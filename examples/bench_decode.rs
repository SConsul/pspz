//! Wall-clock decode benchmark for an NGPR (`.pspz`) file.
//!
//! Reports the median `read_bytes` time over 3 in-process runs plus a
//! determinism checksum over the decoded Gaussians (must reproduce
//! run-to-run and across code changes that preserve the decoded output).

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
    assert_eq!(args.len(), 2, "usage: bench_decode <path.pspz>");
    let file = std::fs::File::open(&args[1]).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let bytes: &[u8] = &mmap;

    let mut times = Vec::with_capacity(3);
    let mut checksums = Vec::with_capacity(3);
    let mut count = 0;
    for _ in 0..3 {
        let t = Instant::now();
        let g = pspz::read_bytes(bytes);
        times.push(t.elapsed().as_secs_f64() * 1e3);
        checksums.push(checksum(&g));
        count = g.count();
    }
    for &c in &checksums {
        assert_eq!(c, checksums[0], "decode not deterministic across runs");
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    println!(
        "splats={count} decode_ms_median={median:.2} checksum={:#018x} runs_ms={times:.2?}",
        checksums[0]
    );
}
