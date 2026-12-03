//! Compile-time-gated coarse runtime profiling for the fixed bench.
//!
//! This module is compiled only with `--features profile-timers`. The normal
//! engine therefore has no counters, clocks, branches, or report formatting
//! from this instrumentation.

use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Bucket {
    BenchTotal,
    BenchBeginNewGame,
    BenchClearTt,
    BenchSearch,
    Ordering,
    LeafEvaluation,
    RfpEvaluation,
    TtOps,
    StateApply,
    Race,
    Count,
}

const BUCKET_COUNT: usize = Bucket::Count as usize;

#[derive(Clone, Copy)]
struct Stat {
    calls: u64,
    nanos: u128,
}

const EMPTY_STAT: Stat = Stat { calls: 0, nanos: 0 };

thread_local! {
    static STATS: RefCell<[Stat; BUCKET_COUNT]> =
        const { RefCell::new([EMPTY_STAT; BUCKET_COUNT]) };
}

/// Records one scope even when it exits early through `return` or `?`.
pub(crate) struct Guard {
    bucket: Bucket,
    started: Instant,
}

impl Guard {
    #[inline]
    pub(crate) fn new(bucket: Bucket) -> Self {
        Self {
            bucket,
            started: Instant::now(),
        }
    }
}

impl Drop for Guard {
    #[inline]
    fn drop(&mut self) {
        record(self.bucket, self.started.elapsed());
    }
}

#[inline]
pub(crate) fn measure<T>(bucket: Bucket, work: impl FnOnce() -> T) -> T {
    let _guard = Guard::new(bucket);
    work()
}

#[inline]
pub(crate) fn record(bucket: Bucket, elapsed: Duration) {
    STATS.with(|stats| {
        let mut stats = stats.borrow_mut();
        let stat = &mut stats[bucket as usize];
        stat.calls = stat.calls.saturating_add(1);
        stat.nanos = stat.nanos.saturating_add(elapsed.as_nanos());
    });
}

pub(crate) fn reset() {
    STATS.with(|stats| *stats.borrow_mut() = [EMPTY_STAT; BUCKET_COUNT]);
}

fn print_row(scope: &str, bucket: &str, stat: Stat, denominator: u128) {
    let share = if denominator == 0 {
        0.0
    } else {
        stat.nanos as f64 / denominator as f64
    };
    println!(
        "profile scope={scope} bucket={bucket} calls={} nanos={} share={share:.6}",
        stat.calls, stat.nanos
    );
}

/// Emit two non-overlapping views: bench phases and children of search.
pub(crate) fn print_report() {
    STATS.with(|stats| {
        let stats = stats.borrow();
        let get = |bucket: Bucket| stats[bucket as usize];

        let bench_total = get(Bucket::BenchTotal);
        let bench_begin = get(Bucket::BenchBeginNewGame);
        let bench_clear = get(Bucket::BenchClearTt);
        let bench_search = get(Bucket::BenchSearch);
        let bench_accounted = bench_begin
            .nanos
            .saturating_add(bench_clear.nanos)
            .saturating_add(bench_search.nanos);
        let bench_residual = Stat {
            calls: 0,
            nanos: bench_total.nanos.saturating_sub(bench_accounted),
        };

        print_row("bench", "total", bench_total, bench_total.nanos);
        print_row(
            "bench",
            "begin_new_game",
            bench_begin,
            bench_total.nanos,
        );
        print_row("bench", "clear_tt", bench_clear, bench_total.nanos);
        print_row("bench", "search", bench_search, bench_total.nanos);
        print_row("bench", "residual", bench_residual, bench_total.nanos);

        let ordering = get(Bucket::Ordering);
        let leaf_evaluation = get(Bucket::LeafEvaluation);
        let rfp_evaluation = get(Bucket::RfpEvaluation);
        let tt_ops = get(Bucket::TtOps);
        let state_apply = get(Bucket::StateApply);
        let race = get(Bucket::Race);
        let search_accounted = ordering
            .nanos
            .saturating_add(leaf_evaluation.nanos)
            .saturating_add(rfp_evaluation.nanos)
            .saturating_add(tt_ops.nanos)
            .saturating_add(state_apply.nanos)
            .saturating_add(race.nanos);
        let search_residual = Stat {
            calls: 0,
            nanos: bench_search.nanos.saturating_sub(search_accounted),
        };

        print_row("search", "ordering", ordering, bench_search.nanos);
        print_row(
            "search",
            "leaf_evaluation",
            leaf_evaluation,
            bench_search.nanos,
        );
        print_row(
            "search",
            "rfp_evaluation",
            rfp_evaluation,
            bench_search.nanos,
        );
        print_row("search", "tt_ops", tt_ops, bench_search.nanos);
        print_row(
            "search",
            "state_apply",
            state_apply,
            bench_search.nanos,
        );
        print_row("search", "race", race, bench_search.nanos);
        print_row(
            "search",
            "residual",
            search_residual,
            bench_search.nanos,
        );
    });
}
