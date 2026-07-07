//! Simulated-network streaming benchmark for an NGPR (`.pspz`) file.
//!
//! Feeds the file in 64 KiB chunks paced to a target bandwidth through two
//! consumption patterns: OLD (buffer compressed bytes until a tier is fully
//! down, then `decode_tier` — what the web viewer does today) and NEW
//! ([`pspz::StreamingDecoder`], which overlaps ZSTD decompression with
//! arrival). Reports each tier's time-to-decoded (ms since transfer start,
//! median of 3 runs) and asserts both patterns reproduce the eager
//! `read_bytes` checksum.

use std::time::{Duration, Instant};

use gaussamer_types::Gaussians;
use pspz::{ProgAccum, StreamEvent, StreamingDecoder};

const CHUNK: usize = 64 * 1024;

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

/// Sleep until `bytes` cumulative bytes are due at `bits_per_sec`. Decode
/// time eats into the slack, so a slow consumer simply stops sleeping —
/// modelling the browser buffering arrivals while wasm is busy.
fn pace(start: Instant, bytes: usize, bits_per_sec: f64) {
    let due = Duration::from_secs_f64(bytes as f64 * 8.0 / bits_per_sec);
    let elapsed = start.elapsed();
    if due > elapsed {
        std::thread::sleep(due - elapsed);
    }
}

struct RunResult {
    tier_ms: Vec<f64>,
    total_ms: f64,
    checksum: u64,
}

/// Today's web pattern: accumulate compressed bytes; once a tier's blob is
/// fully buffered, `decode_tier` it into a fresh per-tier accum (the delta
/// the viewer appends).
fn run_old(bytes: &[u8], bits_per_sec: f64) -> RunResult {
    let start = Instant::now();
    let mut buf = Vec::with_capacity(bytes.len());
    let mut header = None;
    let mut next_tier = 0usize;
    let mut tier_ms = Vec::new();
    let mut sum = 0u64;
    for chunk in bytes.chunks(CHUNK) {
        pace(start, buf.len() + chunk.len(), bits_per_sec);
        buf.extend_from_slice(chunk);
        if header.is_none() {
            if buf.len() < pspz::HEADER_BYTES {
                continue;
            }
            let toc_end = pspz::HEADER_BYTES + buf[13] as usize * 12;
            if buf.len() < toc_end {
                continue;
            }
            header = Some(pspz::parse_header(&buf));
        }
        let h = header.as_ref().unwrap();
        while next_tier < h.tiers.len() {
            let t = h.tiers[next_tier];
            if buf.len() < t.file_offset + t.compressed_size {
                break;
            }
            let mut acc = ProgAccum::with_capacity(t.count, h.sh_degree);
            pspz::decode_tier(
                &buf[t.file_offset..t.file_offset + t.compressed_size],
                &t,
                h.sh_degree,
                h.flags,
                &mut acc,
            );
            sum = sum.wrapping_add(checksum(&acc.into_gaussians(h.sh_degree)));
            tier_ms.push(start.elapsed().as_secs_f64() * 1e3);
            next_tier += 1;
        }
    }
    assert_eq!(
        next_tier,
        header.unwrap().tiers.len(),
        "tiers left undecoded"
    );
    RunResult {
        total_ms: start.elapsed().as_secs_f64() * 1e3,
        tier_ms,
        checksum: sum,
    }
}

/// New pattern: feed every chunk into [`StreamingDecoder`]; decompression
/// overlaps arrival, so only the slice-decode remains at each tier boundary.
fn run_new(bytes: &[u8], bits_per_sec: f64) -> RunResult {
    let start = Instant::now();
    let mut dec = StreamingDecoder::new();
    let mut fed = 0usize;
    let mut tier_ms = Vec::new();
    let mut sum = 0u64;
    for chunk in bytes.chunks(CHUNK) {
        pace(start, fed + chunk.len(), bits_per_sec);
        fed += chunk.len();
        for ev in dec.extend(chunk) {
            match ev {
                StreamEvent::Header(_) => {}
                StreamEvent::TierReady {
                    index: _,
                    gaussians,
                } => {
                    sum = sum.wrapping_add(checksum(&gaussians));
                    tier_ms.push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    assert!(dec.is_done(), "stream not done after full file");
    RunResult {
        total_ms: start.elapsed().as_secs_f64() * 1e3,
        tier_ms,
        checksum: sum,
    }
}

fn median_of_3(runs: &[RunResult]) -> RunResult {
    assert_eq!(runs.len(), 3);
    let n_tiers = runs[0].tier_ms.len();
    let med = |xs: [f64; 3]| -> f64 {
        let mut xs = xs;
        xs.sort_by(f64::total_cmp);
        xs[1]
    };
    for r in runs {
        assert_eq!(r.tier_ms.len(), n_tiers);
        assert_eq!(r.checksum, runs[0].checksum, "checksum varies across runs");
    }
    RunResult {
        tier_ms: (0..n_tiers)
            .map(|i| med([runs[0].tier_ms[i], runs[1].tier_ms[i], runs[2].tier_ms[i]]))
            .collect(),
        total_ms: med([runs[0].total_ms, runs[1].total_ms, runs[2].total_ms]),
        checksum: runs[0].checksum,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 2 || args.len() == 3,
        "usage: bench_stream_net <path.pspz> [old|new|both]"
    );
    let mode = args.get(2).map_or("both", String::as_str);
    let bytes = std::fs::read(&args[1]).unwrap();
    let want = checksum(&pspz::read_bytes(&bytes));
    println!("file_bytes={} eager_checksum={want:#018x}", bytes.len());

    for mbit in [50.0f64, 200.0] {
        let bps = mbit * 1e6;
        let mut results = Vec::new();
        if mode == "old" || mode == "both" {
            let runs: Vec<RunResult> = (0..3).map(|_| run_old(&bytes, bps)).collect();
            results.push(("old", median_of_3(&runs)));
        }
        if mode == "new" || mode == "both" {
            let runs: Vec<RunResult> = (0..3).map(|_| run_new(&bytes, bps)).collect();
            results.push(("new", median_of_3(&runs)));
        }
        for (name, r) in &results {
            assert_eq!(r.checksum, want, "{name} streamed checksum != eager");
            let tiers: Vec<String> = r.tier_ms.iter().map(|ms| format!("{ms:.1}")).collect();
            println!(
                "{mbit:.0}Mbit {name}: tiers_ms=[{}] total_ms={:.1} checksum={:#018x}",
                tiers.join(", "),
                r.total_ms,
                r.checksum
            );
        }
    }
}
