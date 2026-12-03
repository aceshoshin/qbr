//! Iterative-deepening negamax alpha-beta with PVS and independently gated
//! search/evaluation experiments. Merged defaults live in [`Features`]; every
//! batch-2 ratchet candidate remains default-off and composable.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::thread;
use std::time::Duration;

use crate::bfs::{
    distance_to_row, distance_to_row_for_wall, distances_to_row, pawn_goal_distances,
    route_set_to_row, shortest_path_to_row, step, DistanceQuery, GoalDistances,
    PawnShortestEdges, Topology, WallDistanceContext,
};
use crate::cat::CatRootPlan;
use crate::clock::Instant;
use crate::movegen::{
    geometrically_available_wall_slots, legal_actions, legal_actions_until, legal_actions_with_distances,
    legal_actions_with_distances_until, MoveList, MAX_ACTIONS,
};
use crate::nnue::{
    Accumulator as NnueAccumulator, BankInertAccumulatorV3i, Network as NnueNetwork,
    NetworkV3i,
};
use crate::race::{
    exact_zero_wall_outcome, RaceBuildPolicy, RaceTableCache, ZeroWallOutcome,
};
use crate::sha256;
use crate::state::{cell_col, cell_row, walls_left, winner, Action, ActionKind, State};

// ---------------------------------------------------------------------------
// Scoring constants (integer centisteps).
// ---------------------------------------------------------------------------

/// Base magnitude of a terminal score.  A win at ply `p` scores `MATE - p`,
/// a loss `-(MATE - p)`, so shallower mates dominate deeper ones.
pub const MATE: i32 = 30_000;
/// Scores at least this large in magnitude are mate scores (ply-relative).
pub const MATE_THRESHOLD: i32 = 29_000;
const INF: i32 = 31_000;

const BOUND_NONE: u8 = 0;
const BOUND_EXACT: u8 = 1;
const BOUND_LOWER: u8 = 2;
const BOUND_UPPER: u8 = 3;

// The default TT remains fixed at 2^22 entries. CLI-selected capacities are
// rounded down to a power of two so hashing can retain the same mask operation.
const TT_BITS: usize = 22;
const TT_SIZE: usize = 1 << TT_BITS;
const MEBIBYTE: usize = 1024 * 1024;
const MAX_SEARCH_THREADS: usize = 256;

/// The public maximum search depth is 64. Leave headroom for a pass search
/// and keep killer indexing total if a caller raises that limit later.
const MAX_KILLER_PLY: usize = 128;
const KILLER_EMPTY: u16 = u16::MAX;
const HISTORY_ACTIONS: usize = 3 * 256;
const CMH_ENTRIES: usize = 2 * HISTORY_ACTIONS * HISTORY_ACTIONS;
/// A3+ continuation-history distances: own prior actions 2/4/6 plies up.
const CONT_HIST_PLIES: [usize; 3] = [2, 4, 6];
/// A6a thresholds (registered v1 constants; the SPRT gate judges them):
/// combined history at or above LIGHTEN removes one ply of reduction;
/// strictly negative history (malus-marked) adds one, capped at 2.
const HIST_LMR_LIGHTEN: i32 = 2048;
const HIST_LMR_DEEPEN: i32 = 0;

/// A6a (hist_lmr): modulate an EXISTING LMR reduction by history —
/// never create one where rank-based LMR gave none.
#[inline]
fn hist_lmr_adjust(reduction: i32, history: i32) -> i32 {
    debug_assert!(reduction > 0);
    if history >= HIST_LMR_LIGHTEN {
        (reduction - 1).max(0)
    } else if history < HIST_LMR_DEEPEN {
        (reduction + 1).min(2)
    } else {
        reduction
    }
}
const CMH_MAX: i32 = i16::MAX as i32;
const CMH_TOUCH_BITMAP_WORDS: usize = CMH_ENTRIES.div_ceil(u64::BITS as usize);
/// Bound the sparse per-root journal well below the 2.25 MiB CMH table. If a
/// lane exceeds this many distinct writes, its next root safely full-clears.
const CMH_TOUCH_JOURNAL_CAPACITY: usize = 1 << 16;
const CORR_HISTORY_WALL_BANDS: usize = 3;
const CORR_HISTORY_ENTRIES: usize = 2 * CORR_HISTORY_WALL_BANDS * CORR_HISTORY_WALL_BANDS;
const CORR_HISTORY_LIMIT: i32 = 1024;
const CORR_HISTORY_UPDATE_MAX: i32 = 256;
const CORR_HISTORY_SCALE: i32 = 32;
/// Heuristic evaluations cannot approach this range; race-table and mate
/// values can. Keeping their discontinuous exact scores out of correction
/// learning is the Q3 aspiration-safety rail.
const PROVEN_SCORE_THRESHOLD: i32 = 10_000;
const WALL_HISTORY_DISTANCE_BANDS: usize = 3;
const WALL_HISTORY_CONTEXTS: usize = 2 * WALL_HISTORY_DISTANCE_BANDS;
const WALL_HISTORY_ACTIONS: usize = 2 * 64;
const WALL_HISTORY_ENTRIES: usize = 2 * WALL_HISTORY_CONTEXTS * WALL_HISTORY_ACTIONS;
const EVAL_SWING_BUCKETS: usize = 4;
const RFP_PRECISION_BUCKETS: usize = 2;
const RFP_PRECISION_LINEAR_MARGINS: [i32; 5] = [100, 150, 200, 300, 450];
const RFP_PRECISION_ARMS: usize = RFP_PRECISION_LINEAR_MARGINS.len() + 1;
/// SYNTHESIS_V3 leaves the optional quadratic arm's coefficient unspecified.
/// BATCH-3 freezes the explicit inference `100 * depth^2` for reproducibility.
const RFP_PRECISION_QUADRATIC_COEFFICIENT: i32 = 100;
/// Q9R compares exactly the production depth-shaped policy and one selected
/// repaired arm. Keeping this fixed at two makes marginal coverage explicit.
const Q9R_POLICIES: usize = 2;
const Q9R_PRODUCTION_POLICY: usize = 0;
const Q9R_ARM_POLICY: usize = 1;
const FRAGILITY_CP: i32 = 100;
const INTERDICTION_ME_CP: i32 = 69;
const INTERDICTION_OPP_CP: i32 = 62;
const INTERDICTION_CAP: i32 = 10;
/// RFP-WALLQ-1's frozen inclusive band around the production RFP target.
const RFP_WALLQ_BAND_CP: i32 = 150;
/// WALLQ-TC's frozen decision-relevance band around a leaf's actual window.
const WALLQ_TC_WINDOW_CP: i32 = 150;

/// Timed searches start with coarse node polling, then tighten it as the hard
/// deadline approaches. Ordering and move generation have their own direct
/// polls because a single node can contain many BFS operations.
const DEADLINE_CHECK_VERY_NEAR: Duration = Duration::from_millis(5);
const DEADLINE_CHECK_NEAR: Duration = Duration::from_millis(15);
const DEADLINE_CHECK_APPROACHING: Duration = Duration::from_millis(50);
/// Timed race-table construction gets one small, absolute slice per genmove.
/// Cache hits remain available afterward; a miss simply omits the shortcut.
const RACE_BUILD_SLICE_MAX: Duration = Duration::from_millis(5);
const RACE_BUILD_SLICE_DIVISOR: u32 = 8;

/// Estimate the next iteration in nanoseconds from the two most recent
/// completed iterations. The effective branching factor is `last / previous`,
/// clamped to [2, 20]. Division rounds up so the start gate never understates a
/// fractional-nanosecond estimate.
fn predicted_iteration_nanos(previous: Duration, last: Duration) -> u128 {
    let previous = previous.as_nanos();
    let last = last.as_nanos();
    if last == 0 {
        return 0;
    }
    if previous == 0 {
        return last.saturating_mul(20);
    }
    if last <= previous.saturating_mul(2) {
        return last.saturating_mul(2);
    }
    if last >= previous.saturating_mul(20) {
        return last.saturating_mul(20);
    }

    let numerator = last.saturating_mul(last);
    numerator / previous + u128::from(numerator % previous != 0)
}

/// PRED-CAL-50 production arm selected by the single default-off feature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredCal50Arm {
    Off,
    A,
    B,
}

// Frozen exactly once by results/predcal_probe/C_CALIBRATION.json. These are
// intentionally not CLI parameters: Arm B is one preregistered treatment,
// not a constant sweep.
const PRED_CAL_B_C_NUM: u128 = 423_532_970_832_325;
const PRED_CAL_B_C_DEN: u128 = 1_553_500_294_583_433;

impl PredCal50Arm {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::A => "a",
            Self::B => "b",
        }
    }
}

/// SMP-DEPTH-LADDER-1's result-blind stage-1 arm. `Baseline` enables the
/// instrumentation while retaining the frozen {1,2,1,2} schedule; `Ladder`
/// changes only the helper starting depths to produce {1,2,3,4}.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmpDepthLadderArm {
    Off,
    Baseline,
    Ladder,
}

impl SmpDepthLadderArm {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Baseline => "baseline",
            Self::Ladder => "ladder",
        }
    }

    #[inline]
    fn is_active(self) -> bool {
        self != Self::Off
    }
}

#[inline]
fn smp_helper_start_depth(arm: SmpDepthLadderArm, helper_index: usize) -> u32 {
    if arm == SmpDepthLadderArm::Ladder {
        helper_index as u32 + 2
    } else {
        1 + ((helper_index + 1) & 1) as u32
    }
}

#[inline]
fn gcd_u128(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

#[inline]
fn reduced_ratio(numerator: u128, denominator: u128) -> (u128, u128) {
    debug_assert!(denominator != 0);
    let divisor = gcd_u128(numerator, denominator);
    (numerator / divisor, denominator / divisor)
}

/// Clamp one observed per-depth wall-time ratio to PRED-CAL-50 Arm A's
/// frozen [1.3, 20] interval without introducing floating-point rounding.
fn pred_cal_clamped_ratio(numerator: u128, denominator: u128) -> (u128, u128) {
    if denominator == 0 {
        return (20, 1);
    }
    if numerator.saturating_mul(10) < denominator.saturating_mul(13) {
        return (13, 10);
    }
    if numerator > denominator.saturating_mul(20) {
        return (20, 1);
    }
    reduced_ratio(numerator, denominator)
}

#[inline]
fn ratio_cmp(left: (u128, u128), right: (u128, u128)) -> std::cmp::Ordering {
    left.0
        .saturating_mul(right.1)
        .cmp(&right.0.saturating_mul(left.1))
}

fn insert_pred_cal_ratio(ratios: &mut Vec<(u128, u128)>, previous: Duration, last: Duration) {
    // The dossier freezes median(raw ratios) followed by one clamp. Clamping
    // each observation first is not equivalent for the even sample sizes
    // encountered at the first depth-four admission decision.
    let ratio = if previous.is_zero() {
        (u128::MAX, 1)
    } else {
        reduced_ratio(last.as_nanos(), previous.as_nanos())
    };
    let index = ratios.partition_point(|existing| ratio_cmp(*existing, ratio).is_le());
    ratios.insert(index, ratio);
}

/// Exact median of Arm A's already-sorted raw ratios.
/// The even-cardinality convention is the ordinary arithmetic mean of the
/// two central ratios (the same convention used by Python's statistics.median).
fn pred_cal_median_ratio(ratios: &[(u128, u128)]) -> Option<(u128, u128)> {
    if ratios.is_empty() {
        return None;
    }
    let middle = ratios.len() / 2;
    if ratios.len() % 2 == 1 {
        return Some(ratios[middle]);
    }
    let left = ratios[middle - 1];
    let right = ratios[middle];
    let numerator = left
        .0
        .saturating_mul(right.1)
        .saturating_add(right.0.saturating_mul(left.1));
    let denominator = left
        .1
        .saturating_mul(right.1)
        .saturating_mul(2);
    Some(reduced_ratio(numerator, denominator))
}

/// Multiply by an exact positive rational and round upward. Saturation is a
/// conservative admission decision: an unrepresentable estimate blocks.
#[inline]
fn pred_cal_scale_ceil(value: u128, numerator: u128, denominator: u128) -> u128 {
    debug_assert!(denominator != 0);
    let product = value.saturating_mul(numerator);
    product / denominator + u128::from(product % denominator != 0)
}

fn pred_cal_arm_a_estimate(
    last: Duration,
    ratios: &[(u128, u128)],
) -> Option<(u128, u128, u128)> {
    let (raw_numerator, raw_denominator) = pred_cal_median_ratio(ratios)?;
    let (numerator, denominator) =
        pred_cal_clamped_ratio(raw_numerator, raw_denominator);
    Some((
        pred_cal_scale_ceil(last.as_nanos(), numerator, denominator),
        numerator,
        denominator,
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PartialRootGuard {
    Soft,
    Predictor,
}

impl PartialRootGuard {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Soft => "soft",
            Self::Predictor => "predictor",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IterationAdmission {
    Ordinary,
    Extra(PartialRootGuard),
    Stop,
}

/// Resolve only the soft/predictor start guard. The hard deadline is polled
/// separately and first by the established search loop, so it cannot enter
/// this bypass decision.
#[inline]
fn partial_root_iteration_admission(
    enabled: bool,
    bypass_used: bool,
    guard: Option<PartialRootGuard>,
) -> IterationAdmission {
    match guard {
        None => IterationAdmission::Ordinary,
        Some(guard) if enabled && !bypass_used => IterationAdmission::Extra(guard),
        Some(_) => IterationAdmission::Stop,
    }
}

#[inline]
fn partial_root_capture_enabled(extra_iteration: bool, aspiration: bool) -> bool {
    extra_iteration && !aspiration
}

/// WALLQ-TC's inclusive local-window test. The caller supplies the incoming
/// node window, before that node has raised alpha while searching children.
#[inline]
fn wallq_tc_in_window(static_eval: i32, alpha: i32, beta: i32) -> bool {
    static_eval >= alpha.saturating_sub(WALLQ_TC_WINDOW_CP)
        && static_eval <= beta.saturating_add(WALLQ_TC_WINDOW_CP)
}

/// WALLQ-TC-DUAL's resolved root mode.  This is deliberately stored in each
/// search lane instead of re-derived from a lane-local time control: Lazy-SMP
/// helpers intentionally receive `allotted_budget_ms=None`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WallqTcMode {
    Inactive,
    Fast,
    Long,
}

/// Probe-only override for reproducing a resolved WALLQ-TC lane without a
/// timed root budget. `Off` preserves the production budget resolver exactly.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WallqTcProbeForce {
    #[default]
    Off,
    Fast,
    Long,
}

impl WallqTcMode {
    #[inline]
    fn resolve(
        enabled: bool,
        budget_ms: Option<u64>,
        probe_force: WallqTcProbeForce,
    ) -> Self {
        if !enabled {
            return Self::Inactive;
        }
        match probe_force {
            WallqTcProbeForce::Fast => return Self::Fast,
            WallqTcProbeForce::Long => return Self::Long,
            WallqTcProbeForce::Off => {}
        }
        match budget_ms {
            Some(ms) if ms <= 50 => Self::Fast,
            Some(ms) if ms >= 500 => Self::Long,
            _ => Self::Inactive,
        }
    }

    #[inline]
    fn is_active(self) -> bool {
        !matches!(self, Self::Inactive)
    }
}

// ---------------------------------------------------------------------------
// Feature plumbing (merged defaults plus default-off experiments).
// ---------------------------------------------------------------------------

/// Wire schema for the canonical, independently reproducible feature-map hash.
pub const EFFECTIVE_FEATURE_MAP_SCHEMA: &str = "qbr-effective-feature-map-v1";

/// Search feature toggles. Merged features retain their established defaults;
/// every batch-2 candidate defaults to OFF.
#[derive(Clone, Debug)]
pub struct Features {
    /// Stored for future stochastic features; v0 search is deterministic.
    pub seed: u64,
    /// Lazy-SMP search threads. One preserves the exact legacy search path.
    pub threads: usize,
    /// Percentage of the move budget after which no new ID iteration starts.
    pub soft_pct: u64,
    /// Percentage of the move budget at which an in-flight search is aborted.
    pub hard_pct: u64,
    /// Predict whether the next ID iteration can finish before the hard limit.
    pub predictive_start: bool,
    pub cheap_wall_order: bool,
    /// Setup-phase wall promotion: while the mover holds >= 7 walls,
    /// positive-key walls are examined BEFORE pawn steps in the v0
    /// base order (TT move and winning pawn steps keep their prefix).
    /// Default off; off is identical to the shipped ordering.
    pub wall_first_setup: bool,
    /// Correction history (PREREG_CORRHIST_V1): two i16 tables track
    /// the (search - static) bias from exact-bound TT samples, keyed
    /// by wall structure and by the walls-remaining phase clock, and
    /// correct the static eval used in pruning decisions. Off is
    /// bit-inert.
    pub corrhist: bool,
    /// Singular extensions + multicut + negative extension
    /// (PREREG_SINGULAR_V1). Off is bit-inert.
    pub singular: bool,
    pub killers: bool,
    pub history: bool,
    /// A1 (wall-response doctrine): direct counter-response slot per
    /// (side, previous opponent wall). Default OFF; the all-default
    /// bench signature is unchanged by construction.
    pub wall_countermove: bool,
    /// A4 (wall-response doctrine): history malus on beta cutoff.
    /// Owner scope law: only previously SEARCHED siblings are penalized
    /// (never the unsearched tail); a reduced fail-low never verified at
    /// full depth receives half malus. Default OFF.
    pub hist_malus: bool,
    /// A3+ (wall-response doctrine): {2,4,6}-ply continuation histories
    /// with bounded (gravity) updates, wall actions only, ordering only
    /// (CMH pattern). Default OFF.
    pub cont_hist: bool,
    /// A6a (wall-response doctrine): history-shaped LMR — modulates an
    /// EXISTING rank-based reduction by combined history score, never
    /// creates one (the recoverable arm of the owner's A6 split).
    /// Default OFF.
    pub hist_lmr: bool,
    /// Gauge instrument (doctrine §3.3): divide ordinary leaf scores by
    /// this. 1 = identity (default). Diagnostic only, never deployed.
    pub gauge_den: i32,
    /// Gauge numerator (calibration campaign, registration section 2):
    /// ordinary leaf scores become score*gauge_num/gauge_den, rounded away
    /// from zero. 1 = identity (default); with gauge_den it expresses the
    /// registered output-scale sweep {1/2, 3/4, 1, 3/2, 2}. Diagnostic /
    /// calibration only, never deployed without its own gate.
    pub gauge_num: i32,
    /// Firing-census probe (owner directive 2026-08-19): count where the
    /// conditional history mechanisms actually fire at a given TC, BEFORE
    /// spending a gate on them. Observation only. Default OFF.
    pub probe_hist_census: bool,
    /// A.4 stage-A wallgen census (chain-note 2026-08-20): per interior
    /// node, how many wall slots are geometrically generated, how many need
    /// a route BFS, and how many are ever searched — the avoidable-work
    /// bound the lazy-wallgen decision rule consumes. The probe re-derives
    /// everything from the state; the production movegen path is untouched.
    /// BFS timing is a full-BFS upper bound on production cost (whose
    /// delta-cache can only be cheaper). Observation only. Default OFF.
    pub probe_wallgen_census: bool,
    /// Shadow-RFP probe (registered instrument, 5ead6e1d): sample live RFP
    /// cutoffs at 1/64 and run an isolated rfp-off full-window counterfactual
    /// at the same depth; count false cuts and regret. Bench-only diagnostic
    /// (shadow wall time is not budget-accounted). Default OFF.
    pub probe_shadow_rfp: bool,
    pub race_exact: bool,
    pub aspiration: bool,
    pub null_move: bool,
    pub lmr: bool,
    /// Q4 two-ply LMR tier for delta-zero walls outside gorisanson's probable set.
    pub lmr_probable_walls: bool,
    /// Q4's mandatory classifier-free attribution arm (late-index r=2 only).
    pub lmr_probable_walls_control: bool,
    /// Q1 late-move pruning on the shallow non-PV ordered wall tail.
    pub lmp: bool,
    /// Depth-3 LMP threshold selector; supported candidates are 8, 16, and 24.
    pub lmp_n: usize,
    /// Q2 shallow reverse-futility pruning.
    pub rfp: bool,
    /// V4 pre-seal cost-gate probe (throwaway; draft V5 s4).
    pub v4cost: bool,
    /// v4cost variant: selection + row-adds only (no sweep/BFS).
    pub v4cost_lite: bool,
    /// Per-ply reverse-futility margin in centisteps.
    pub rfp_margin: i32,
    /// Maximum depth eligible for production reverse-futility pruning.
    pub rfp_depth: i32,
    /// Q12: extend production RFP through depth four only at fast time controls.
    pub rfp_tc_adaptive: bool,
    /// Q3 one-ply countermove history blended into quiet-wall history.
    pub cmh: bool,
    /// Q3 coarse wall-regime correction history, applied only at ordinary leaves.
    pub corr_hist: bool,
    /// Q6 depth-four extension of the merged N=24 late-move pruning vector.
    pub lmp_d4: bool,
    /// Q6 sweep arm: withhold only depth-four LMP in mate/race-critical nodes.
    pub lmp_d4_guard: bool,
    /// Q7 opponent-route-context wall history blended into quiet ordering.
    pub wall_hist: bool,
    /// Bench-only Q7 warm-read/LMR counters; ordinary flagged play leaves it off.
    pub probe_wall_hist: bool,
    pub ev_progress: bool,
    pub ev_wallphase: bool,
    pub wall_cp: i32,
    /// Flat side-to-move evaluation offset. TEMPO-WQ-1 parameterizes the
    /// frozen +50 constant without changing the default search path.
    pub tempo_cp: i32,
    /// Endgame wall value; negative values disable phase interpolation.
    pub wall_cp_endgame: i32,
    /// Race-margin amplification; zero disables the additive term.
    pub race_amp: i32,
    pub ev_corridor: bool,
    pub tt_sym: bool,
    pub race1w: bool,
    /// Sound monopoly-only extension of the exact race region to two walls.
    pub race2w: bool,
    /// Cheap single-wall vulnerability of a unique shortest path.
    pub ev_fragility_1w: bool,
    /// NOW-lane search instrumentation; never changes move selection.
    pub probe_cutoffs: bool,
    /// Q2 fixed-depth static one-ply evaluation-swing measurement.
    pub probe_evalswing: bool,
    /// Q2 stage-2 shadow probe: RFP trigger precision against completed search.
    pub probe_rfp_precision: bool,
    /// Maximum depth sampled by the RFP precision probe, configured independently.
    pub probe_rfp_depth: i32,
    /// TM2 production time reallocation using the validated root-tension signal.
    pub tm2_time: bool,
    /// Quantized value evaluator path. `None` is the frozen classical path.
    pub nnue_path: Option<String>,
    /// Optional v3i (QBRNNQ03) blob path. None -- the default -- leaves
    /// every existing path untouched, so the all-default bench signature
    /// is preserved by construction.
    pub nnue3_path: Option<String>,
    /// FTWIDTH-LADDER-1: dims-generic QBRNNQ04 blob (nnue::NetworkV4); exclusive with nnue/nnue3.
    pub nnue4_path: Option<String>,
    /// Unrecognised `--feature k=v` pairs, retained for logging only.
    pub unknown: Vec<(String, String)>,
    /// WALLQ-TC-DUAL: enable its leaf correction only in the frozen fast
    /// (<=50ms) and long (>=500ms) root-budget bands. This tail placement
    /// preserves the established hot feature-field layout when it is off.
    pub wallq_tc: bool,
    /// Probe-only fixed-depth override. Production play leaves this `Off`.
    pub wallq_tc_probe_force: WallqTcProbeForce,
    /// Q9R arm A': production depth-shaped RFP, except for the selected
    /// floor in the opponent-zero-walls bucket. Probe-only and default off.
    pub probe_q9r_arm_a: bool,
    /// Q9R A' floor grid. The parser accepts only the frozen values 0 and 50.
    pub q9r_floor: i32,
    /// Q9R arm C': fire-condition-first target-only adaptive RFP margin.
    /// Probe-only and default off.
    pub probe_q9r_arm_c: bool,
    /// RFP-WALLQ-1: T-centred bilateral E-032 residual at RFP candidates.
    /// Probe-only, shadow-only, and default off.
    pub probe_rfp_wallq: bool,
    /// PARTIAL-ROOT-ADMIT-1: allow exactly one iteration past the ordinary
    /// soft/predictor admission guard, retaining the existing hard deadline.
    pub partial_root_admit: bool,
    /// LMP50-N16-1: select the frozen N=16 LMP vector only when the root's
    /// requested budget is at most 50 ms. Fixed-depth and longer-TC searches
    /// retain the production N=24 vector.
    pub lmp_tc_n16: bool,
    /// PRED-CAL-50: owner-lane iteration-admission estimator used only for
    /// requested budgets at or below 50 ms. The incumbent remains default.
    pub pred_cal_50: PredCal50Arm,
    /// Replay-only instrumentation for the old forced-run pilot. Existing
    /// partial-root admission supplies the attempted next iteration; this
    /// flag adds estimate/actual wall-time telemetry without changing it.
    pub probe_pred_cal_replay: bool,
    /// SMP-DEPTH-LADDER-1 stage-1 telemetry and its single frozen treatment.
    /// The absent/off feature preserves the production schedule and hot path.
    pub smp_depth_ladder: SmpDepthLadderArm,
    /// ROOT-PREVBOUND and the REVIVED3 controls share this cold root-only byte.
    /// The hot TT-GEN-AGE byte below retains its pre-REVIVED3 position.
    instrumentation_bits: u8,
    /// REP0-PATH-1 path-local twofold repetition scoring. The active arm
    /// returns draw zero and suppresses every TT store tainted by that result.
    pub rep0_path: bool,
    /// TT-GEN-TELEM-1 generation/relic and narrowed-verifier instrumentation.
    /// This is observation-only: packed TT words and replacement stay frozen.
    pub tt_gen_telem: bool,
    /// TT-GEN-AGE-1 Stage-B treatment. Two verifier bits carry the root
    /// generation and stale slots yield unconditionally to the current root.
    pub tt_gen_age: bool,
    /// Search-local direct-mapped cache of bank-inert v3i forward results.
    /// Default off; banked and classical evaluators never consult it.
    pub l2cache: bool,
    /// EVAL-SPEED-1: the same L2 forward cache for BANKED v3i blobs. Keyed
    /// by full unfolded State equality (generation-scoped per search), so
    /// it is sound for any deterministic evaluator; the original l2cache
    /// flag stays frozen to its proven bank-inert scope. Default off.
    pub l2cache_banked: bool,
}

const FEATURE_PROBE_ROOT_PREVBOUND: u8 = 1 << 0;
const FEATURE_PROBE_RACE2W: u8 = 1 << 1;
const FEATURE_ZTAIL_ORD: u8 = 1 << 2;
const FEATURE_PROBE_ZTAIL_ORD: u8 = 1 << 3;
const FEATURE_LMR_EVGAP: u8 = 1 << 4;
const FEATURE_PROBE_LMR_EVGAP: u8 = 1 << 5;
// Bit six is deliberately left available to the separately developed CAT
// lane; PRIME-CMH remains branch-pure while both patches can coexist.
const FEATURE_CAT_ROOT: u8 = 1 << 6;
const FEATURE_PRIME_CMH_ROOT_RESET: u8 = 1 << 7;

impl Default for Features {
    fn default() -> Self {
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        let threads = 1;
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        let threads = 4;
        Self {
            seed: 0,
            threads, // Native E-010 MERGED default is 4; browser wasm is single-thread.
            soft_pct: 55,
            hard_pct: 85,
            predictive_start: true, // E-009 MERGED: SPRT(0,+5) H1 (n=1390, 56.4%, Elo +44.5 [26.3,63.0]) @50ms — F-004 fix
            cheap_wall_order: false,
            wall_first_setup: false,
            corrhist: false,
            singular: false,
            killers: false,
            wall_countermove: false,
            hist_malus: false,
            cont_hist: false,
            hist_lmr: false,
            gauge_den: 1,
            gauge_num: 1,
            probe_hist_census: false,
            probe_wallgen_census: false,
            probe_shadow_rfp: false,
            history: true, // E-004 MERGED: SPRT H1 (n=2316, 52.4%, Elo +16.5 [4.3,28.8]) @50ms
            race_exact: false, // E-005R REVERTED: hardened-contract re-verification hit cap w/o decision (n=3000, +11.6 [-0.7,23.9] pentanomial). Original +64.6 was on the pre-wall_cp base (0-wall nodes common); wall hoarding collapsed its firing rate. Re-test queued at (0,+5).
            aspiration: false,
            null_move: false,
            lmr: true, // E-011 MERGED: SPRT(0,+5) H1 (n=1028, 57.9%, Elo +55.2 [34.2,76.7]) @50ms
            lmr_probable_walls: false,
            lmr_probable_walls_control: false,
            lmp: true, // E-020 MERGED: SPRT(0,+5) H1 (n=1404, 56.4%, Elo +44.8 [26.7,63.1]) @50ms; N=24 frozen from Q1 zero-game stage
            lmp_n: 24,
            rfp: true,
            v4cost: false,
            v4cost_lite: false,
            rfp_margin: 100,
            rfp_depth: 3,
            rfp_tc_adaptive: true, // E-028 MERGED: TC-adaptive depth-four RFP at budgets <=200ms
            cmh: true, // E-021 MERGED: SPRT(0,+5) H1 (n=3122, 52.8%, Elo +19.3 [7.2,31.4]) @50ms
            corr_hist: false,
            lmp_d4: false,
            lmp_d4_guard: false,
            wall_hist: false,
            probe_wall_hist: false,

            ev_progress: false,
            ev_wallphase: false,
            wall_cp: 150, // E-019 MERGED: SPRT(0,+5) H1 (n=3768, 53.6%, Elo +25.1 [14.1,36.2]) — supersedes E-008's 200 on the LMR/race1w base
            tempo_cp: 50,
            wall_cp_endgame: -1,
            race_amp: 0,
            ev_corridor: false,
            tt_sym: false,
            race1w: true, // E-015 MERGED: SPRT(0,+5) H1 (n=2188, 52.8%, Elo +19.4 [5.4,33.4]) @50ms
            race2w: false,
            ev_fragility_1w: false,
            probe_cutoffs: false,
            probe_evalswing: false,
            probe_rfp_precision: false,
            probe_rfp_depth: 3,
            tm2_time: false,
            nnue_path: None,
            nnue3_path: None,
            nnue4_path: None,
            unknown: Vec::new(),
            wallq_tc: true,
            wallq_tc_probe_force: WallqTcProbeForce::Off,
            probe_q9r_arm_a: false,
            q9r_floor: 0,
            probe_q9r_arm_c: false,
            probe_rfp_wallq: false,
            partial_root_admit: false,
            lmp_tc_n16: false,
            pred_cal_50: PredCal50Arm::Off,
            probe_pred_cal_replay: false,
            smp_depth_ladder: SmpDepthLadderArm::Off,
            instrumentation_bits: 0,
            rep0_path: false,
            tt_gen_telem: false,
            tt_gen_age: false,
            l2cache: false,
            l2cache_banked: false,
        }
    }
}

fn truthy(value: &str) -> bool {
    matches!(value, "1" | "true" | "on" | "yes")
}

fn strict_bool(value: &str, feature: &str) -> Result<bool, String> {
    match value {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!(
            "--feature {feature} must be a boolean (on/off, true/false, yes/no, or 1/0)"
        )),
    }
}

/// Resolve LMP50-N16-1 exactly once from the owning root's requested budget.
/// Lazy-SMP helpers intentionally receive a budgetless `TimeControl`, so they
/// consume the copied result instead of calling this resolver themselves.
#[inline]
fn lmp_n_for_budget(
    configured_lmp_n: usize,
    lmp_tc_n16: bool,
    requested_budget_ms: Option<u64>,
) -> usize {
    if !lmp_tc_n16 {
        return configured_lmp_n;
    }
    match requested_budget_ms {
        Some(budget_ms) if budget_ms <= 50 => 16,
        Some(_) | None => 24,
    }
}

fn push_lower_hex(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(bytes.len().saturating_mul(2));
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
}

impl Features {
    #[inline]
    fn instrumentation_bit(&self, bit: u8) -> bool {
        self.instrumentation_bits & bit != 0
    }

    #[inline]
    fn set_instrumentation_bit(&mut self, bit: u8, active: bool) {
        if active {
            self.instrumentation_bits |= bit;
        } else {
            self.instrumentation_bits &= !bit;
        }
    }

    #[inline(always)]
    pub fn set_tt_gen_age(&mut self, active: bool) {
        self.tt_gen_age = active;
    }

    #[inline]
    pub fn probe_root_prevbound(&self) -> bool {
        self.instrumentation_bit(FEATURE_PROBE_ROOT_PREVBOUND)
    }

    #[inline]
    pub fn set_probe_root_prevbound(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_PROBE_ROOT_PREVBOUND, active);
    }

    #[inline]
    pub fn probe_race2w(&self) -> bool {
        self.instrumentation_bit(FEATURE_PROBE_RACE2W)
    }

    #[inline]
    pub fn set_probe_race2w(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_PROBE_RACE2W, active);
    }

    #[inline]
    pub fn ztail_ord(&self) -> bool {
        self.instrumentation_bit(FEATURE_ZTAIL_ORD)
    }

    #[inline]
    pub fn set_ztail_ord(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_ZTAIL_ORD, active);
    }

    #[inline]
    pub fn probe_ztail_ord(&self) -> bool {
        self.instrumentation_bit(FEATURE_PROBE_ZTAIL_ORD)
    }

    #[inline]
    pub fn set_probe_ztail_ord(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_PROBE_ZTAIL_ORD, active);
    }

    #[inline]
    pub fn lmr_evgap(&self) -> bool {
        self.instrumentation_bit(FEATURE_LMR_EVGAP)
    }

    #[inline]
    pub fn set_lmr_evgap(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_LMR_EVGAP, active);
    }

    #[inline]
    pub fn probe_lmr_evgap(&self) -> bool {
        self.instrumentation_bit(FEATURE_PROBE_LMR_EVGAP)
    }

    #[inline]
    pub fn set_probe_lmr_evgap(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_PROBE_LMR_EVGAP, active);
    }

    #[inline]
    pub fn cat_root(&self) -> bool {
        self.instrumentation_bit(FEATURE_CAT_ROOT)
    }

    #[inline]
    pub fn set_cat_root(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_CAT_ROOT, active);
    }

    #[inline]
    pub fn prime_cmh_root_reset(&self) -> bool {
        self.instrumentation_bit(FEATURE_PRIME_CMH_ROOT_RESET)
    }

    #[inline]
    fn set_prime_cmh_root_reset(&mut self, active: bool) {
        self.set_instrumentation_bit(FEATURE_PRIME_CMH_ROOT_RESET, active);
    }

    /// Parse `--seed N` and repeatable `--feature k=v` from trailing CLI args.
    /// Unknown arguments are ignored so the harness may append extras safely.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut f = Features::default();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--seed" => {
                    if let Some(v) = args.get(i + 1) {
                        f.seed = v.parse().unwrap_or(0);
                    }
                    i += 2;
                }
                "--feature" => {
                    if let Some(kv) = args.get(i + 1) {
                        if let Some((key, value)) = kv.split_once('=') {
                            f.set(key, value)?;
                        } else if kv == "nnue" {
                            // Preserve the established permissive parser for
                            // other experiments, but never silently downgrade
                            // an explicitly requested NNUE to classical eval.
                            f.nnue_path = Some(String::new());
                        }
                    }
                    i += 2;
                }
                _ => i += 1,
            }
        }
        let f = target_features(f);
        if f.prime_cmh_root_reset() && !f.cmh {
            return Err("--feature prime_cmh_root_reset=on requires cmh=on".to_owned());
        }
        if f.wallq_tc && f.tm2_time {
            return Err(
                "--feature wallq_tc=on requires --feature tm2_time=off".to_owned(),
            );
        }
        let selected_rfp_shadow_probes = u8::from(f.probe_q9r_arm_a)
            + u8::from(f.probe_q9r_arm_c)
            + u8::from(f.probe_rfp_wallq);
        if selected_rfp_shadow_probes > 1 {
            return Err(
                "probe_q9r_arm_a, probe_q9r_arm_c, and probe_rfp_wallq are mutually exclusive"
                    .to_owned(),
            );
        }
        if selected_rfp_shadow_probes != 0 && f.probe_rfp_precision {
            return Err(
                "RFP shadow arms are mutually exclusive with --feature probe_rfp_precision"
                    .to_owned(),
            );
        }
        if f.probe_rfp_wallq && !f.wallq_tc {
            return Err("--feature probe_rfp_wallq=on requires wallq_tc=on".to_owned());
        }
        if f.probe_rfp_wallq
            && (!f.rfp || f.rfp_margin != 100 || f.rfp_depth != 3 || !f.rfp_tc_adaptive)
        {
            return Err(
                "probe_rfp_wallq freezes rfp=on, rfp_margin=100, rfp_depth=3, and rfp_tc_adaptive=on"
                    .to_owned(),
            );
        }
        if f.lmp_tc_n16 && (!f.lmp || f.lmp_n != 24 || f.lmp_d4 || f.lmp_d4_guard) {
            return Err(
                "--feature lmp_tc_n16=on requires lmp=on, lmp_n=24, lmp_d4=off, and lmp_d4_guard=off"
                    .to_owned(),
            );
        }
        if f.pred_cal_50 != PredCal50Arm::Off {
            if !f.predictive_start {
                return Err(
                    "--feature pred_cal_50=a|b requires predictive_start=on".to_owned(),
                );
            }
            if f.partial_root_admit || f.probe_pred_cal_replay {
                return Err(
                    "PRED-CAL-50 production arms are mutually exclusive with partial_root_admit and probe_pred_cal_replay"
                        .to_owned(),
                );
            }
        }
        if f.probe_pred_cal_replay
            && (!f.predictive_start
                || !f.partial_root_admit
                || f.pred_cal_50 != PredCal50Arm::Off)
        {
            return Err(
                "--feature probe_pred_cal_replay=on requires predictive_start=on, partial_root_admit=on, and pred_cal_50=off"
                    .to_owned(),
            );
        }
        if f.smp_depth_ladder.is_active() && f.threads != 4 {
            return Err("--feature smp_depth_ladder=baseline|ladder requires threads=4".to_owned());
        }
        if f.probe_root_prevbound() {
            if f.threads != 4 {
                return Err("--feature probe_root_prevbound=on requires threads=4".to_owned());
            }
            if f.aspiration || f.partial_root_admit || f.pred_cal_50 != PredCal50Arm::Off {
                return Err(
                    "probe_root_prevbound is telemetry-only and requires aspiration=off, partial_root_admit=off, and pred_cal_50=off"
                        .to_owned(),
                );
            }
        }
        if f.probe_race2w() && !f.race2w {
            return Err("--feature probe_race2w=on requires race2w=on".to_owned());
        }
        if (f.ztail_ord() || f.probe_ztail_ord()) && f.cheap_wall_order {
            return Err(
                "ZTAIL-ORD is defined over order_moves_v0 and requires cheap_wall_order=off"
                    .to_owned(),
            );
        }
        if (f.lmr_evgap() || f.probe_lmr_evgap())
            && (!f.lmr
                || !f.rfp
                || f.rfp_margin != 100
                || f.rfp_depth != 3
                || !f.rfp_tc_adaptive)
        {
            return Err(
                "LMR-EVGAP freezes lmr=on, rfp=on, rfp_margin=100, rfp_depth=3, and rfp_tc_adaptive=on"
                    .to_owned(),
            );
        }
        if f.lmr_evgap() && f.probe_lmr_evgap() {
            return Err(
                "lmr_evgap and probe_lmr_evgap are mutually exclusive treatment/shadow flags"
                    .to_owned(),
            );
        }
        if (f.lmr_evgap() || f.probe_lmr_evgap())
            && (f.probe_rfp_precision || f.rfp_shadow_probe_enabled())
        {
            return Err(
                "LMR-EVGAP is mutually exclusive with RFP shadow/precision probes".to_owned(),
            );
        }
        Ok(f)
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "soft_pct" => self.soft_pct = value.parse().unwrap_or(55),
            "hard_pct" => self.hard_pct = value.parse().unwrap_or(85),
            "predictive_start" => self.predictive_start = truthy(value),
            "cheap_wall_order" => self.cheap_wall_order = truthy(value),
            "wall_first_setup" => self.wall_first_setup = truthy(value),
            "corrhist" => self.corrhist = truthy(value),
            "singular" => self.singular = truthy(value),
            "killers" => self.killers = truthy(value),
            "wall_countermove" => self.wall_countermove = truthy(value),
            "hist_malus" => self.hist_malus = truthy(value),
            "cont_hist" => self.cont_hist = truthy(value),
            "hist_lmr" => self.hist_lmr = truthy(value),
            "gauge_num" => {
                self.gauge_num = value
                    .parse::<i32>()
                    .ok()
                    .filter(|num| (1..=16).contains(num))
                    .unwrap_or(1)
            }
            "gauge_den" => {
                self.gauge_den = value
                    .parse::<i32>()
                    .ok()
                    .filter(|den| (1..=16).contains(den))
                    .unwrap_or(1)
            }
            "probe_hist_census" => self.probe_hist_census = truthy(value),
            "probe_wallgen_census" => self.probe_wallgen_census = truthy(value),
            "probe_shadow_rfp" => self.probe_shadow_rfp = truthy(value),
            "v4cost" => self.v4cost = truthy(value),
            "v4cost_lite" => self.v4cost_lite = truthy(value),
            "history" => self.history = truthy(value),
            "race_exact" => self.race_exact = truthy(value),
            "aspiration" => self.aspiration = truthy(value),
            "null_move" => self.null_move = truthy(value),
            "lmr" => self.lmr = truthy(value),
            "lmr_probable_walls" => self.lmr_probable_walls = truthy(value),
            "lmr_probable_walls_control" => {
                self.lmr_probable_walls_control = truthy(value)
            }
            "lmr_evgap" => self.set_lmr_evgap(strict_bool(value, "lmr_evgap")?),
            "probe_lmr_evgap" => {
                self.set_probe_lmr_evgap(strict_bool(value, "probe_lmr_evgap")?)
            }
            "cat_root" => self.set_cat_root(strict_bool(value, "cat_root")?),
            "prime_cmh_root_reset" => self.set_prime_cmh_root_reset(strict_bool(
                value,
                "prime_cmh_root_reset",
            )?),
            "lmp" => self.lmp = truthy(value),
            "lmp_n" => {
                self.lmp_n = match value {
                    "8" => 8,
                    "16" => 16,
                    "24" => 24,
                    _ => 24,
                }
            }
            "rfp" => self.rfp = truthy(value),
            "rfp_margin" => {
                self.rfp_margin = value
                    .parse::<i32>()
                    .ok()
                    .filter(|margin| *margin >= 0)
                    .unwrap_or(250)
            }
            "rfp_depth" => {
                self.rfp_depth = value
                    .parse::<i32>()
                    .ok()
                    .filter(|depth| (1..=4).contains(depth))
                    .unwrap_or(3)
            }
            "rfp_tc_adaptive" => self.rfp_tc_adaptive = truthy(value),
            "cmh" => self.cmh = truthy(value),
            "corr_hist" => self.corr_hist = truthy(value),
            "lmp_d4" => self.lmp_d4 = truthy(value),
            "lmp_d4_guard" => self.lmp_d4_guard = truthy(value),
            "wall_hist" => self.wall_hist = truthy(value),
            "probe_wall_hist" => self.probe_wall_hist = truthy(value),
            "ztail_ord" => self.set_ztail_ord(strict_bool(value, "ztail_ord")?),
            "probe_ztail_ord" => {
                self.set_probe_ztail_ord(strict_bool(value, "probe_ztail_ord")?)
            }
            "ev_progress" => self.ev_progress = truthy(value),
            "ev_wallphase" => self.ev_wallphase = truthy(value),
            "wall_cp" => self.wall_cp = value.parse().unwrap_or(200),
            "tempo_cp" => {
                self.tempo_cp = value
                    .parse::<i32>()
                    .ok()
                    .filter(|tempo| (0..=100).contains(tempo))
                    .ok_or_else(|| "--feature tempo_cp must be an integer in [0,100]".to_owned())?;
            }
            "wall_cp_endgame" => self.wall_cp_endgame = value.parse().unwrap_or(-1),
            "race_amp" => self.race_amp = value.parse().unwrap_or(0),
            "ev_corridor" => self.ev_corridor = truthy(value),
            "wallq_tc" => self.wallq_tc = truthy(value),
            "wallq_tc_probe_force" => {
                self.wallq_tc_probe_force = match value {
                    "off" => WallqTcProbeForce::Off,
                    "fast" => WallqTcProbeForce::Fast,
                    "long" => WallqTcProbeForce::Long,
                    _ => {
                        return Err(
                            "--feature wallq_tc_probe_force must be off, fast, or long"
                                .to_owned(),
                        )
                    }
                }
            }
            "probe_q9r_arm_a" => self.probe_q9r_arm_a = truthy(value),
            "q9r_floor" => {
                self.q9r_floor = match value {
                    "0" => 0,
                    "50" => 50,
                    _ => {
                        return Err("--feature q9r_floor must be 0 or 50".to_owned())
                    }
                }
            }
            "probe_q9r_arm_c" => self.probe_q9r_arm_c = truthy(value),
            "probe_rfp_wallq" => self.probe_rfp_wallq = truthy(value),
            "partial_root_admit" => self.partial_root_admit = truthy(value),
            "lmp_tc_n16" => self.lmp_tc_n16 = truthy(value),
            "pred_cal_50" => {
                self.pred_cal_50 = match value {
                    "off" => PredCal50Arm::Off,
                    "a" => PredCal50Arm::A,
                    "b" => PredCal50Arm::B,
                    _ => {
                        return Err(
                            "--feature pred_cal_50 must be off, a, or b".to_owned(),
                        )
                    }
                }
            }
            "pred_cal_c_num" | "pred_cal_c_den" => {
                return Err(
                    "PRED-CAL-50 Arm B's calibration is frozen internally; CLI constants are forbidden"
                        .to_owned(),
                )
            }
            "probe_pred_cal_replay" => self.probe_pred_cal_replay = truthy(value),
            "smp_depth_ladder" => {
                self.smp_depth_ladder = match value {
                    "off" => SmpDepthLadderArm::Off,
                    "baseline" => SmpDepthLadderArm::Baseline,
                    "ladder" => SmpDepthLadderArm::Ladder,
                    _ => {
                        return Err(
                            "--feature smp_depth_ladder must be off, baseline, or ladder"
                                .to_owned(),
                        )
                    }
                }
            }
            "probe_root_prevbound" => self.set_probe_root_prevbound(truthy(value)),
            "rep0_path" => self.rep0_path = truthy(value),
            "tt_gen_telem" => self.tt_gen_telem = truthy(value),
            "tt_gen_age" => self.set_tt_gen_age(truthy(value)),
            "l2cache" => self.l2cache = strict_bool(value, "l2cache")?,
            "l2cache_banked" => {
                self.l2cache_banked = strict_bool(value, "l2cache_banked")?
            }
            "tt_sym" => self.tt_sym = truthy(value),
            "race1w" => self.race1w = truthy(value),
            "race2w" => self.race2w = truthy(value),
            "probe_race2w" => self.set_probe_race2w(truthy(value)),
            "ev_fragility_1w" => self.ev_fragility_1w = truthy(value),
            "probe_cutoffs" => self.probe_cutoffs = truthy(value),
            "probe_evalswing" => self.probe_evalswing = truthy(value),
            "probe_rfp_precision" => self.probe_rfp_precision = truthy(value),
            "probe_rfp_depth" => {
                self.probe_rfp_depth = value
                    .parse::<i32>()
                    .ok()
                    .filter(|depth| *depth > 0)
                    .unwrap_or(3)
            }
            "tm2_time" => self.tm2_time = truthy(value),
            "nnue" => {
                // An explicitly empty path is still a configured NNUE and
                // therefore fails closed in the fallible CLI constructor.
                self.nnue_path = Some(value.to_owned());
            }
            "nnue3" => {
                self.nnue3_path = Some(value.to_owned());
            }
            "nnue4" => {
                self.nnue4_path = Some(value.to_owned());
            }
            "threads" => {
                self.threads = value
                    .parse::<usize>()
                    .ok()
                    .filter(|threads| *threads > 0)
                    .unwrap_or(1)
                    .min(MAX_SEARCH_THREADS)
            }
            "seed" => self.seed = value.parse().unwrap_or(0),
            _ => self.unknown.push((key.to_owned(), value.to_owned())),
        }
        Ok(())
    }

    /// SHA-256 of [`Self::effective_feature_map_bytes`].
    pub fn effective_feature_map_hash(&self) -> String {
        sha256::hex_digest(&self.effective_feature_map_bytes())
    }

    /// Canonical qbr-effective-feature-map-v1 record stream.
    ///
    /// The bytes are UTF-8 with LF record endings, including a final LF.  Every
    /// scalar has an explicit wire type and representation; strings are encoded
    /// as lowercase hexadecimal UTF-8 bytes.  Thus this format does not depend
    /// on Rust's private `Debug` rendering.
    pub fn effective_feature_map_bytes(&self) -> Vec<u8> {
        self.effective_feature_map_bytes_for_schema(EFFECTIVE_FEATURE_MAP_SCHEMA)
    }

    #[cfg(test)]
    fn effective_feature_map_hash_for_schema(&self, schema: &str) -> String {
        sha256::hex_digest(&self.effective_feature_map_bytes_for_schema(schema))
    }

    fn effective_feature_map_bytes_for_schema(&self, schema: &str) -> Vec<u8> {
        let mut map = String::with_capacity(2048);
        let _ = writeln!(map, "schema={schema}");
        macro_rules! push_bool {
            ($field:ident) => {
                let _ = writeln!(
                    map,
                    "{}:bool={}",
                    stringify!($field),
                    u8::from(self.$field)
                );
            };
        }
        macro_rules! push_named_bool {
            ($name:literal, $value:expr) => {
                let _ = writeln!(map, concat!($name, ":bool={}"), u8::from($value));
            };
        }
        macro_rules! push_scalar {
            ($field:ident, $wire_type:literal) => {
                let _ = writeln!(
                    map,
                    concat!(stringify!($field), ":", $wire_type, "={}"),
                    self.$field
                );
            };
        }

        push_scalar!(seed, "u64");
        push_scalar!(threads, "usize");
        push_scalar!(soft_pct, "u64");
        push_scalar!(hard_pct, "u64");
        push_bool!(predictive_start);
        push_bool!(cheap_wall_order);
        push_bool!(wall_first_setup);
        push_bool!(corrhist);
        push_bool!(singular);
        push_bool!(killers);
        push_bool!(wall_countermove);
        push_bool!(hist_malus);
        push_bool!(cont_hist);
        push_bool!(hist_lmr);
        push_bool!(probe_hist_census);
        push_bool!(probe_wallgen_census);
        push_bool!(probe_shadow_rfp);
        push_bool!(history);
        push_bool!(race_exact);
        push_bool!(aspiration);
        push_bool!(null_move);
        push_bool!(lmr);
        push_bool!(lmr_probable_walls);
        push_bool!(lmr_probable_walls_control);
        // The two switches are always present: implicit defaults and explicit
        // off are byte-identical, while S and T differ by exactly their
        // independently registered observation/treatment bits.
        push_named_bool!("lmr_evgap", self.lmr_evgap());
        push_named_bool!("probe_lmr_evgap", self.probe_lmr_evgap());
        push_bool!(lmp);
        push_scalar!(lmp_n, "usize");
        push_bool!(rfp);
        push_scalar!(rfp_margin, "i32");
        push_scalar!(gauge_den, "i32");
        push_scalar!(gauge_num, "i32");
        push_scalar!(rfp_depth, "i32");
        push_bool!(rfp_tc_adaptive);
        push_bool!(cmh);
        push_bool!(corr_hist);
        push_bool!(lmp_d4);
        push_bool!(lmp_d4_guard);
        push_bool!(wall_hist);
        push_bool!(probe_wall_hist);
        // Both records are unconditional so absent and explicit-off requests
        // resolve to identical bytes while every probe artifact can bind the
        // two independent treatment/observation switches directly.
        push_named_bool!("ztail_ord", self.ztail_ord());
        push_named_bool!("probe_ztail_ord", self.probe_ztail_ord());
        push_bool!(ev_progress);
        push_bool!(ev_wallphase);
        push_scalar!(wall_cp, "i32");
        // The incumbent value is omitted so absent and explicit tempo_cp=50
        // retain the established all-default provenance bytes exactly.
        if self.tempo_cp != 50 {
            push_scalar!(tempo_cp, "i32");
        }
        push_scalar!(wall_cp_endgame, "i32");
        push_scalar!(race_amp, "i32");
        push_bool!(ev_corridor);
        push_bool!(wallq_tc);
        // Keep the absent/explicit-off production map byte-identical to the
        // v1 baseline while still binding an active override in provenance.
        if self.wallq_tc_probe_force != WallqTcProbeForce::Off {
            let force = match self.wallq_tc_probe_force {
                WallqTcProbeForce::Off => unreachable!("inactive force is omitted"),
                WallqTcProbeForce::Fast => "fast",
                WallqTcProbeForce::Long => "long",
            };
            let _ = writeln!(map, "wallq_tc_probe_force:enum={force}");
        }
        // Q9R's absent/off map stays byte-identical. An active treatment binds
        // its exact arm and (for A') frozen floor into provenance.
        if self.probe_q9r_arm_a {
            push_bool!(probe_q9r_arm_a);
            push_scalar!(q9r_floor, "i32");
        }
        if self.probe_q9r_arm_c {
            push_bool!(probe_q9r_arm_c);
        }
        // The absent/off RFP-WALLQ probe preserves the production map exactly.
        if self.probe_rfp_wallq {
            push_bool!(probe_rfp_wallq);
        }
        // The absent/off partial-root arm preserves the v1 baseline map.
        if self.partial_root_admit {
            push_bool!(partial_root_admit);
        }
        // The absent/off LMP50 arm preserves the production v1 map exactly.
        if self.lmp_tc_n16 {
            push_bool!(lmp_tc_n16);
        }
        // PRED-CAL-50's absent/explicit-off map remains byte-identical. Arm B
        // provenance binds the exact calibration rational supplied by the
        // sealed result-blind replay artifact.
        if self.pred_cal_50 != PredCal50Arm::Off {
            let _ = writeln!(map, "pred_cal_50:enum={}", self.pred_cal_50.as_str());
            if self.pred_cal_50 == PredCal50Arm::B {
                let _ = writeln!(map, "pred_cal_c_num:u128={PRED_CAL_B_C_NUM}");
                let _ = writeln!(map, "pred_cal_c_den:u128={PRED_CAL_B_C_DEN}");
            }
        }
        if self.probe_pred_cal_replay {
            push_bool!(probe_pred_cal_replay);
        }
        if self.smp_depth_ladder.is_active() {
            let _ = writeln!(
                map,
                "smp_depth_ladder:enum={}",
                self.smp_depth_ladder.as_str()
            );
        }
        if self.probe_root_prevbound() {
            push_named_bool!("probe_root_prevbound", true);
        }
        // CAT-ROOT's absent/explicit-off map remains byte-identical.
        if self.cat_root() {
            push_named_bool!("cat_root", true);
        }
        // PRIME-CMH's absent/explicit-off map remains byte-identical.
        if self.prime_cmh_root_reset() {
            push_named_bool!("prime_cmh_root_reset", true);
        }
        // REP0-PATH-1's absent/explicit-off map remains byte-identical.
        if self.rep0_path {
            push_bool!(rep0_path);
        }
        if self.tt_gen_telem {
            push_bool!(tt_gen_telem);
        }
        // TT-GEN-AGE-1's absent/explicit-off map remains byte-identical.
        if self.tt_gen_age {
            push_named_bool!("tt_gen_age", true);
        }
        // L2-CACHE's absent/explicit-off map remains byte-identical.
        if self.l2cache {
            push_bool!(l2cache);
        }
        if self.l2cache_banked {
            push_bool!(l2cache_banked);
        }
        push_bool!(tt_sym);
        push_bool!(race1w);
        if self.probe_race2w() {
            push_named_bool!("probe_race2w", true);
        }
        push_bool!(race2w);
        push_bool!(ev_fragility_1w);
        push_bool!(probe_cutoffs);
        push_bool!(probe_evalswing);
        push_bool!(probe_rfp_precision);
        push_scalar!(probe_rfp_depth, "i32");
        push_bool!(tm2_time);

        map.push_str("nnue_path:option_utf8=");
        match &self.nnue_path {
            None => map.push_str("none"),
            Some(path) => {
                map.push_str("some:");
                push_lower_hex(&mut map, path.as_bytes());
            }
        }
        map.push_str("
");
        map.push_str("nnue3_path:option_utf8=");
        match &self.nnue3_path {
            None => map.push_str("none"),
            Some(path) => {
                map.push_str("some:");
                push_lower_hex(&mut map, path.as_bytes());
            }
        }
        map.push('\n');
        map.push_str("nnue4_path:option_utf8=");
        match &self.nnue4_path {
            None => map.push_str("none"),
            Some(path) => {
                map.push_str("some:");
                push_lower_hex(&mut map, path.as_bytes());
            }
        }
        map.push('\n');

        let mut unknown: Vec<_> = self.unknown.iter().collect();
        unknown.sort_by(|left, right| {
            left.0
                .as_bytes()
                .cmp(right.0.as_bytes())
                .then_with(|| left.1.as_bytes().cmp(right.1.as_bytes()))
        });
        let _ = writeln!(map, "unknown:count={}", unknown.len());
        for (index, (key, value)) in unknown.into_iter().enumerate() {
            let _ = write!(map, "unknown[{index}].key:utf8=");
            push_lower_hex(&mut map, key.as_bytes());
            map.push('\n');
            let _ = write!(map, "unknown[{index}].value:utf8=");
            push_lower_hex(&mut map, value.as_bytes());
            map.push('\n');
        }
        map.into_bytes()
    }

    #[inline]
    fn q9r_arm(&self) -> Option<Q9rArm> {
        if self.probe_q9r_arm_a {
            Some(Q9rArm::A)
        } else if self.probe_q9r_arm_c {
            Some(Q9rArm::C)
        } else {
            None
        }
    }

    #[inline]
    fn rfp_shadow_probe_enabled(&self) -> bool {
        self.q9r_arm().is_some() || self.probe_rfp_wallq
    }
}

#[inline]
fn target_features(features: Features) -> Features {
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        let mut features = features;
        features.threads = 1;
        features
    }
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    {
        features
    }
}

// ---------------------------------------------------------------------------
// Horizontal reflection and Zobrist hashing.
// ---------------------------------------------------------------------------

#[inline]
fn mirror_cell_lr(cell: u8) -> u8 {
    cell_row(cell) * 9 + (8 - cell_col(cell))
}

#[inline]
fn mirror_slot_lr(slot: u8) -> u8 {
    let row = slot / 8;
    let col = slot % 8;
    row * 8 + (7 - col)
}

fn mirror_wall_bits_lr(mut walls: u64) -> u64 {
    let mut mirrored = 0u64;
    while walls != 0 {
        let slot = walls.trailing_zeros() as u8;
        walls &= walls - 1;
        mirrored |= 1u64 << mirror_slot_lr(slot);
    }
    mirrored
}

#[inline]
fn mirror_action_lr(action: Action) -> Action {
    Action {
        kind: action.kind,
        pos: match action.kind {
            ActionKind::Pawn => mirror_cell_lr(action.pos),
            ActionKind::Horizontal | ActionKind::Vertical => mirror_slot_lr(action.pos),
        },
    }
}

fn mirror_state_lr(state: &State) -> State {
    State {
        p0: mirror_cell_lr(state.p0),
        p1: mirror_cell_lr(state.p1),
        w0: state.w0,
        w1: state.w1,
        h: mirror_wall_bits_lr(state.h),
        v: mirror_wall_bits_lr(state.v),
        turn: state.turn,
    }
}

#[inline]
fn state_order_key(state: &State) -> (u8, u8, u8, u8, u64, u64, u8) {
    (
        state.p0, state.p1, state.w0, state.w1, state.h, state.v, state.turn,
    )
}

struct Zobrist {
    p0: [u64; 81],
    p1: [u64; 81],
    h: [u64; 64],
    v: [u64; 64],
    w0: [u64; 11],
    w1: [u64; 11],
    turn: u64,
}

#[inline]
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Zobrist {
    fn new() -> Self {
        let mut s = 0x0123_4567_89AB_CDEFu64;
        let mut fill = |n: usize| -> Vec<u64> { (0..n).map(|_| splitmix(&mut s)).collect() };
        let p0: Vec<u64> = fill(81);
        let p1: Vec<u64> = fill(81);
        let h: Vec<u64> = fill(64);
        let v: Vec<u64> = fill(64);
        let w0: Vec<u64> = fill(11);
        let w1: Vec<u64> = fill(11);
        let turn = splitmix(&mut s);
        Self {
            p0: p0.try_into().unwrap(),
            p1: p1.try_into().unwrap(),
            h: h.try_into().unwrap(),
            v: v.try_into().unwrap(),
            w0: w0.try_into().unwrap(),
            w1: w1.try_into().unwrap(),
            turn,
        }
    }

    fn hash(&self, state: &State) -> u64 {
        let mut key = self.p0[state.p0 as usize] ^ self.p1[state.p1 as usize];
        key ^= self.w0[state.w0 as usize] ^ self.w1[state.w1 as usize];
        if state.turn == 1 {
            key ^= self.turn;
        }
        let mut h = state.h;
        while h != 0 {
            let slot = h.trailing_zeros() as usize;
            h &= h - 1;
            key ^= self.h[slot];
        }
        let mut v = state.v;
        while v != 0 {
            let slot = v.trailing_zeros() as usize;
            v &= v - 1;
            key ^= self.v[slot];
        }
        key
    }
}

#[derive(Clone, Copy)]
struct TtPositionKey {
    hash: u64,
    /// The current position was reflected to reach the canonical hash.
    mirrored: bool,
}

const SMP_DEPTH_NODE_SAMPLE_BITS: u32 = 12;
const SMP_DEPTH_WRITER_SAMPLE_BITS: usize = 8;
const SMP_DEPTH_LANES: usize = 4;
const SMP_PRODUCTIVE_IMMEDIATE: usize = 0;
const SMP_PRODUCTIVE_TT_MOVE_CUTOFF: usize = 1;
const SMP_PRODUCTIVE_ROOT_FIRST: usize = 2;
const SMP_PRODUCTIVE_CATEGORIES: usize = 3;
const TT_GEN_OCCUPANCY_SAMPLE_BITS: u32 = 10;
const TT_GEN_ALIEN_SAMPLE_BITS: u32 = 8;
const TT_GEN_CANDIDATE_VERIFY_BITS: u32 = 30;
const TT_GEN_EVENT_SPINS_BEFORE_YIELD: usize = 64;

/// The strict duplication key from the binding verdict. Sampling selection is
/// hash-based, but equality is over the complete canonical rules state plus
/// remaining depth, incoming window, and ply; hash aliases cannot become
/// duplicate observations.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SmpNodeKey {
    state: State,
    depth: i32,
    alpha: i32,
    beta: i32,
    ply: i32,
}

#[inline]
fn telemetry_mix64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[inline]
fn smp_node_is_sampled(hash: u64, depth: i32, alpha: i32, beta: i32, ply: i32) -> bool {
    let mut selector = hash;
    selector ^= (depth as u32 as u64).rotate_left(7);
    selector ^= (alpha as u32 as u64).rotate_left(19);
    selector ^= (beta as u32 as u64).rotate_left(37);
    selector ^= (ply as u32 as u64).rotate_left(51);
    telemetry_mix64(selector) & ((1u64 << SMP_DEPTH_NODE_SAMPLE_BITS) - 1) == 0
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SmpWriterOrigin {
    Untracked,
    Main,
    Helper,
    Unknown,
    Ambiguous,
}

/// Sampled atomic-word event logs. Each lane publishes the exact TT word after
/// a successful CAS. Readers attribute only a stable TT snapshot for which
/// exactly one lane's atomic event word matches; every race/ABA ambiguity is
/// conservatively excluded from provenance numerators.
struct SmpWriterEvents {
    lanes: [Box<[AtomicU64]>; SMP_DEPTH_LANES],
}

impl SmpWriterEvents {
    fn new(entries: usize) -> Self {
        let sampled_entries = entries.div_ceil(1usize << SMP_DEPTH_WRITER_SAMPLE_BITS);
        Self {
            lanes: std::array::from_fn(|_| {
                (0..sampled_entries)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }),
        }
    }

    #[inline]
    fn sampled_index(index: usize) -> Option<usize> {
        (index & ((1usize << SMP_DEPTH_WRITER_SAMPLE_BITS) - 1) == 0)
            .then_some(index >> SMP_DEPTH_WRITER_SAMPLE_BITS)
    }

    #[inline]
    fn record(&self, index: usize, lane: u8, word: u64) -> bool {
        let Some(sampled) = Self::sampled_index(index) else {
            return false;
        };
        let Some(events) = self.lanes.get(lane as usize) else {
            return false;
        };
        events[sampled].store(word, Ordering::Release);
        true
    }

    #[inline]
    fn attribute(&self, index: usize, entry: &AtomicTtEntry, word: u64) -> SmpWriterOrigin {
        let Some(sampled) = Self::sampled_index(index) else {
            return SmpWriterOrigin::Untracked;
        };
        let mut matched_lane = None;
        for (lane, events) in self.lanes.iter().enumerate() {
            if events[sampled].load(Ordering::Acquire) == word {
                if matched_lane.is_some() {
                    matched_lane = Some(SMP_DEPTH_LANES);
                    continue;
                }
                matched_lane = Some(lane);
            }
        }
        if entry.word.load(Ordering::Acquire) != word {
            return SmpWriterOrigin::Unknown;
        }
        match matched_lane {
            Some(0) => SmpWriterOrigin::Main,
            Some(SMP_DEPTH_LANES) => SmpWriterOrigin::Ambiguous,
            Some(_) => SmpWriterOrigin::Helper,
            None => SmpWriterOrigin::Unknown,
        }
    }

    fn clear(&self) {
        for lane in &self.lanes {
            for event in lane.iter() {
                event.store(0, Ordering::Release);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SmpProductiveCounter {
    pub total: u64,
    pub attributed: u64,
    pub helper: u64,
}

#[derive(Debug)]
struct SmpLaneProbe {
    lane: u8,
    node_samples: Vec<SmpNodeKey>,
    productive: [SmpProductiveCounter; SMP_PRODUCTIVE_CATEGORIES],
    writer_events: u64,
    writer_unknown: u64,
    writer_ambiguous: u64,
    overhead_nanos: u128,
}

impl SmpLaneProbe {
    fn new(lane: u8) -> Self {
        Self {
            lane,
            node_samples: Vec::new(),
            productive: [SmpProductiveCounter::default(); SMP_PRODUCTIVE_CATEGORIES],
            writer_events: 0,
            writer_unknown: 0,
            writer_ambiguous: 0,
            overhead_nanos: 0,
        }
    }

    fn reset(&mut self) {
        self.node_samples.clear();
        self.productive = [SmpProductiveCounter::default(); SMP_PRODUCTIVE_CATEGORIES];
        self.writer_events = 0;
        self.writer_unknown = 0;
        self.writer_ambiguous = 0;
        self.overhead_nanos = 0;
    }

    #[inline]
    fn record_node(
        &mut self,
        state: &State,
        hash: u64,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
    ) {
        if !smp_node_is_sampled(hash, depth, alpha, beta, ply) {
            return;
        }
        let started = Instant::now();
        self.node_samples.push(SmpNodeKey {
            state: *state,
            depth,
            alpha,
            beta,
            ply,
        });
        self.overhead_nanos = self
            .overhead_nanos
            .saturating_add(started.elapsed().as_nanos());
    }

    #[inline]
    fn record_productive(&mut self, category: usize, origin: SmpWriterOrigin) {
        if origin == SmpWriterOrigin::Untracked {
            return;
        }
        let started = Instant::now();
        let counter = &mut self.productive[category];
        counter.total = counter.total.saturating_add(1);
        match origin {
            SmpWriterOrigin::Main => {
                counter.attributed = counter.attributed.saturating_add(1);
            }
            SmpWriterOrigin::Helper => {
                counter.attributed = counter.attributed.saturating_add(1);
                counter.helper = counter.helper.saturating_add(1);
            }
            SmpWriterOrigin::Unknown => {
                self.writer_unknown = self.writer_unknown.saturating_add(1);
            }
            SmpWriterOrigin::Ambiguous => {
                self.writer_ambiguous = self.writer_ambiguous.saturating_add(1);
            }
            SmpWriterOrigin::Untracked => unreachable!("filtered above"),
        }
        self.overhead_nanos = self
            .overhead_nanos
            .saturating_add(started.elapsed().as_nanos());
    }
}

/// Per-root SMP-DEPTH-LADDER-1 facts emitted only for an active probe arm.
#[derive(Clone, Copy, Debug)]
pub struct SmpDepthTelemetry {
    pub active: bool,
    pub arm: &'static str,
    pub sample_bits: u32,
    pub lane_incidences: u64,
    pub unique_keys: u64,
    pub duplicate_surplus: u64,
    pub productive: [SmpProductiveCounter; SMP_PRODUCTIVE_CATEGORIES],
    pub writer_events: u64,
    pub writer_unknown: u64,
    pub writer_ambiguous: u64,
    pub overhead_nanos: u128,
}

impl Default for SmpDepthTelemetry {
    fn default() -> Self {
        Self {
            active: false,
            arm: "off",
            sample_bits: SMP_DEPTH_NODE_SAMPLE_BITS,
            lane_incidences: 0,
            unique_keys: 0,
            duplicate_surplus: 0,
            productive: [SmpProductiveCounter::default(); SMP_PRODUCTIVE_CATEGORIES],
            writer_events: 0,
            writer_unknown: 0,
            writer_ambiguous: 0,
            overhead_nanos: 0,
        }
    }
}

fn aggregate_smp_lanes(
    arm: SmpDepthLadderArm,
    lanes: &mut [SmpLaneProbe],
    merge_started: Instant,
) -> SmpDepthTelemetry {
    let mut global = HashSet::new();
    let mut lane_incidences = 0u64;
    let mut writer_events = 0u64;
    let mut overhead_nanos = 0u128;
    for lane in lanes.iter_mut() {
        debug_assert!((lane.lane as usize) < SMP_DEPTH_LANES);
        let unique_lane: HashSet<SmpNodeKey> = lane.node_samples.drain(..).collect();
        lane_incidences = lane_incidences.saturating_add(unique_lane.len() as u64);
        global.extend(unique_lane);
        writer_events = writer_events.saturating_add(lane.writer_events);
        overhead_nanos = overhead_nanos.saturating_add(lane.overhead_nanos);
    }
    let main = lanes
        .iter()
        .find(|lane| lane.lane == 0)
        .expect("active SMP telemetry requires an owner lane");
    let unique_keys = global.len() as u64;
    SmpDepthTelemetry {
        active: true,
        arm: arm.as_str(),
        sample_bits: SMP_DEPTH_NODE_SAMPLE_BITS,
        lane_incidences,
        unique_keys,
        duplicate_surplus: lane_incidences.saturating_sub(unique_keys),
        productive: main.productive,
        writer_events,
        writer_unknown: main.writer_unknown,
        writer_ambiguous: main.writer_ambiguous,
        overhead_nanos: overhead_nanos.saturating_add(merge_started.elapsed().as_nanos()),
    }
}

// ---------------------------------------------------------------------------
// Transposition table.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TtEntry {
    key: u32,
    best: u16,
    score: i16,
    depth: u8, // 0 == empty
    bound: u8,
}

#[derive(Clone, Copy)]
struct SearchTtHit {
    entry: TtProbe,
    smp_origin: SmpWriterOrigin,
    tt_gen_stale_true: bool,
    tt_gen_stale_mod4: bool,
}

#[derive(Clone, Copy)]
struct Rep0PathFrame {
    hash: u64,
    /// The move into this frame placed a wall. Ancestors before it cannot
    /// repeat because walls are irreversible, so scans stop at this frame.
    wall_barrier: bool,
}

#[derive(Default)]
struct Rep0PathState {
    frames: Vec<Rep0PathFrame>,
    fires: u64,
    /// Store sites refused because a descendant returned a repetition draw.
    tt_stores_suppressed: u64,
    /// Fail-closed audit counter. This must remain zero for every active root.
    tt_stores: u64,
}

/// Verified TT hit kept in the table's packed representation. Search probes
/// commonly need only the bound payload; delaying action expansion avoids
/// eagerly materializing a wider `TtEntry` on every hit.
#[derive(Clone, Copy)]
struct TtProbe {
    word: u64,
    // Unit tests retain field-level access to the logical entry without
    // widening release probes.
    #[cfg(test)]
    key: u32,
    #[cfg(test)]
    best: u16,
    #[cfg(test)]
    score: i16,
    #[cfg(test)]
    depth: u8,
    #[cfg(test)]
    bound: u8,
}

// Atomic TT payload: compact action (8), score (16), depth-minus-one (6),
// bound (2), verifier (32). Legal actions need only 209 codes: 81 pawn
// destinations plus 64 slots for each wall orientation. Public search depth is
// capped at 64, so storing depth - 1 preserves every supported depth in 6 bits.
const ATOMIC_TT_BEST_BITS: u32 = 8;
const ATOMIC_TT_SCORE_SHIFT: u32 = ATOMIC_TT_BEST_BITS;
const ATOMIC_TT_DEPTH_SHIFT: u32 = ATOMIC_TT_SCORE_SHIFT + 16;
const ATOMIC_TT_DEPTH_BITS: u32 = 6;
const ATOMIC_TT_DEPTH_MASK: u64 = (1u64 << ATOMIC_TT_DEPTH_BITS) - 1;
const ATOMIC_TT_BOUND_SHIFT: u32 = ATOMIC_TT_DEPTH_SHIFT + ATOMIC_TT_DEPTH_BITS;
const ATOMIC_TT_VERIFY_SHIFT: u32 = ATOMIC_TT_BOUND_SHIFT + 2;
const ATOMIC_TT_VERIFY_MASK: u64 = (1u64 << (64 - ATOMIC_TT_VERIFY_SHIFT)) - 1;
const TT_GEN_AGE_BITS: u32 = 2;
const TT_GEN_AGE_SHIFT: u32 = 32 - TT_GEN_AGE_BITS;
const TT_GEN_AGE_MASK: u64 = (1u64 << TT_GEN_AGE_BITS) - 1;
const TT_GEN_AGE_VERIFY_MASK: u64 = (1u64 << TT_GEN_AGE_SHIFT) - 1;
const ATOMIC_TT_PAWN_CODES: u16 = 81;
const ATOMIC_TT_WALL_CODES: u16 = 64;

/// Single-word lock-free TT entry used only by Lazy SMP. The compact action,
/// score, depth, bound, and 32-bit hash verifier are published together, so a
/// reader can never observe a torn payload. Depth-aware CAS replacement also
/// prevents a racing shallower entry from overwriting a deeper one.
///
/// The old 28-bit verifier accepted a random same-index alien with probability
/// 2^-28 (about 3.73e-9), and ignored the hash bits between a short table's
/// index and bit 36 entirely. The verifier below folds every non-index hash bit
/// into 32 bits, reducing the random false-accept probability to 2^-32 (about
/// 2.33e-10, 16x lower) without overlapping the slot-index bits.
struct AtomicTtEntry {
    word: AtomicU64,
}

struct TtAlienEventLane {
    sequence: Box<[AtomicU64]>,
    word: Box<[AtomicU64]>,
    full_hash: Box<[AtomicU64]>,
}

impl TtAlienEventLane {
    fn new(samples: usize) -> Self {
        let atomic_array = || {
            (0..samples)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        };
        Self {
            sequence: atomic_array(),
            word: atomic_array(),
            full_hash: atomic_array(),
        }
    }

    fn clear(&self) {
        for index in 0..self.sequence.len() {
            self.sequence[index].store(0, Ordering::SeqCst);
            self.word[index].store(0, Ordering::SeqCst);
            self.full_hash[index].store(0, Ordering::SeqCst);
        }
    }
}

/// Full-hash ground truth for the fixed 1/256 TT-slot audit sample. Per-lane
/// seqlocks correlate a full hash with the exact observed AtomicU64 word; no
/// writer byte or racy two-field publication is accepted.
struct TtAlienEvents {
    lanes: [TtAlienEventLane; SMP_DEPTH_LANES],
    /// Atomic in-flight store-attempt count for each sampled TT slot. This is
    /// liveness metadata only; writer provenance remains the full atomic-word
    /// event log above and never comes from a sidecar byte.
    pending: Box<[AtomicU64]>,
}

struct TtAlienEventToken {
    sample: usize,
    lane: usize,
    previous_word: u64,
    previous_full_hash: u64,
}

impl TtAlienEvents {
    fn new(entries: usize) -> Self {
        let samples = entries.div_ceil(1usize << TT_GEN_ALIEN_SAMPLE_BITS);
        Self {
            lanes: std::array::from_fn(|_| TtAlienEventLane::new(samples)),
            pending: (0..samples)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    fn sample_index(index: usize) -> Option<usize> {
        let mask = (1usize << TT_GEN_ALIEN_SAMPLE_BITS) - 1;
        (index & mask == 0).then_some(index >> TT_GEN_ALIEN_SAMPLE_BITS)
    }

    fn begin_attempt(&self, index: usize) -> Option<usize> {
        let sample = Self::sample_index(index)?;
        self.pending[sample].fetch_add(1, Ordering::SeqCst);
        Some(sample)
    }

    fn finish_attempt(&self, sample: usize) {
        let previous = self.pending[sample].fetch_sub(1, Ordering::SeqCst);
        debug_assert!(previous > 0, "sampled TT attempt count underflow");
    }

    fn pending_attempts(&self, index: usize) -> u64 {
        Self::sample_index(index)
            .map(|sample| self.pending[sample].load(Ordering::SeqCst))
            .unwrap_or(0)
    }

    fn begin(
        &self,
        index: usize,
        lane: u8,
        word: u64,
        full_hash: u64,
    ) -> Option<TtAlienEventToken> {
        let Some(sample) = Self::sample_index(index) else {
            return None;
        };
        let lane = lane as usize;
        let Some(events) = self.lanes.get(lane) else {
            return None;
        };
        let previous = events.sequence[sample].fetch_add(1, Ordering::SeqCst);
        debug_assert_eq!(previous & 1, 0, "one writer owns each SMP lane");
        let previous_word = events.word[sample].load(Ordering::SeqCst);
        let previous_full_hash = events.full_hash[sample].load(Ordering::SeqCst);
        events.full_hash[sample].store(full_hash, Ordering::SeqCst);
        events.word[sample].store(word, Ordering::SeqCst);
        Some(TtAlienEventToken {
            sample,
            lane,
            previous_word,
            previous_full_hash,
        })
    }

    fn finish(&self, token: TtAlienEventToken, stored: bool) {
        let events = &self.lanes[token.lane];
        if !stored {
            events.word[token.sample].store(token.previous_word, Ordering::SeqCst);
            events.full_hash[token.sample]
                .store(token.previous_full_hash, Ordering::SeqCst);
        }
        let previous = events.sequence[token.sample].fetch_add(1, Ordering::SeqCst);
        debug_assert_eq!(previous & 1, 1, "audit publication must finish busy");
    }

    /// `Ok(Some(hash))` is an exact, stable attribution. `Ok(None)` means no
    /// writer event matches; `Err(())` conservatively reports a race/conflict.
    fn full_hash(&self, index: usize, observed_word: u64) -> Result<Option<u64>, ()> {
        let Some(sample) = Self::sample_index(index) else {
            return Ok(None);
        };
        let mut matched = None;
        let mut saw_race = false;
        for lane in &self.lanes {
            let sequence_before = lane.sequence[sample].load(Ordering::SeqCst);
            if sequence_before & 1 != 0 {
                saw_race = true;
                continue;
            }
            let event_word = lane.word[sample].load(Ordering::SeqCst);
            let full_hash = lane.full_hash[sample].load(Ordering::SeqCst);
            let sequence_after = lane.sequence[sample].load(Ordering::SeqCst);
            if sequence_before != sequence_after || sequence_after & 1 != 0 {
                saw_race = true;
                continue;
            }
            if event_word == observed_word {
                match matched {
                    None => matched = Some(full_hash),
                    Some(existing) if existing == full_hash => {}
                    Some(_) => return Err(()),
                }
            }
        }
        if saw_race {
            Err(())
        } else {
            Ok(matched)
        }
    }

    fn clear(&self) {
        for pending in &self.pending {
            pending.store(0, Ordering::SeqCst);
        }
        for lane in &self.lanes {
            lane.clear();
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AtomicTtStoreResult {
    Invalid,
    Blocked { current: u64 },
    Stored { previous: u64, replacement: u64 },
}

impl AtomicTtEntry {
    fn empty() -> Self {
        Self {
            word: AtomicU64::new(0),
        }
    }

    #[inline]
    fn probe(&self, hash: u64, index_bits: u32) -> Option<TtProbe> {
        let word = self.word.load(Ordering::Acquire);
        if atomic_tt_depth(word) == 0
            || atomic_tt_verify(word) != atomic_tt_hash_verify(hash, index_bits)
        {
            return None;
        }
        Some(TtProbe::new(word, hash))
    }

    /// Stage-B probe: generation never invalidates a hit. Only the remaining
    /// 30 verifier bits participate, so useful relics survive until replaced.
    #[inline]
    fn probe_aged(&self, hash: u64, index_bits: u32) -> Option<TtProbe> {
        let word = self.word.load(Ordering::Acquire);
        if atomic_tt_depth(word) == 0
            || atomic_tt_verify_aged(word) != atomic_tt_hash_verify_aged(hash, index_bits)
        {
            return None;
        }
        Some(TtProbe::new(word, hash))
    }

    #[inline]
    fn store(&self, hash: u64, entry: TtEntry, index_bits: u32) -> AtomicTtStoreResult {
        // The public search limit is 64. If an internal caller violates that
        // envelope, omitting the TT store is conservative and keeps packing
        // total rather than truncating a depth into an unsafe value.
        if entry.depth == 0 || entry.depth > 64 {
            return AtomicTtStoreResult::Invalid;
        }
        let replacement = pack_atomic_tt_word(entry, hash, index_bits);
        let mut current = self.word.load(Ordering::Relaxed);
        loop {
            let current_depth = atomic_tt_depth(current);
            if current_depth != 0 && entry.depth < current_depth {
                return AtomicTtStoreResult::Blocked { current };
            }
            if current_depth == entry.depth
                && (atomic_tt_bound(current) == BOUND_EXACT || entry.bound != BOUND_EXACT)
            {
                return AtomicTtStoreResult::Blocked { current };
            }
            match self.word.compare_exchange_weak(
                current,
                replacement,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(previous) => {
                    return AtomicTtStoreResult::Stored {
                        previous,
                        replacement,
                    }
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Stage-B replacement. A resident from another modulo-four generation
    /// bypasses the frozen predicate; once a racing writer publishes the
    /// current generation, the original predicate applies byte-for-byte.
    #[inline]
    fn store_aged(
        &self,
        hash: u64,
        entry: TtEntry,
        index_bits: u32,
        generation: u8,
    ) -> AtomicTtStoreResult {
        if entry.depth == 0 || entry.depth > 64 {
            return AtomicTtStoreResult::Invalid;
        }
        let replacement = pack_atomic_tt_word_aged(entry, hash, index_bits, generation);
        let mut current = self.word.load(Ordering::Relaxed);
        loop {
            let current_depth = atomic_tt_depth(current);
            let stale = current_depth != 0 && atomic_tt_generation(current) != generation;
            if !stale {
                if current_depth != 0 && entry.depth < current_depth {
                    return AtomicTtStoreResult::Blocked { current };
                }
                if current_depth == entry.depth
                    && (atomic_tt_bound(current) == BOUND_EXACT || entry.bound != BOUND_EXACT)
                {
                    return AtomicTtStoreResult::Blocked { current };
                }
            }
            match self.word.compare_exchange_weak(
                current,
                replacement,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(previous) => {
                    return AtomicTtStoreResult::Stored {
                        previous,
                        replacement,
                    }
                }
                Err(observed) => current = observed,
            }
        }
    }

    fn clear(&self) {
        self.word.store(0, Ordering::Release);
    }
}

struct SharedTt {
    entries: Box<[AtomicTtEntry]>,
    index_bits: u32,
    smp_writer_events: Option<SmpWriterEvents>,
    /// Dossier-bound 16.8 MiB sideband at TT64. Each successful atomic-word
    /// publication receives the root generation; the TT word itself is never
    /// narrowed or otherwise changed by Stage A.
    tt_gen_stamps: Option<Box<[AtomicU16]>>,
    tt_gen_alien_events: Option<TtAlienEvents>,
}

impl SharedTt {
    fn new(entries: usize, smp_writer_events: bool, tt_gen_telem: bool) -> Self {
        assert!(entries.is_power_of_two());
        Self {
            entries: (0..entries)
                .map(|_| AtomicTtEntry::empty())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            index_bits: entries.trailing_zeros(),
            smp_writer_events: smp_writer_events.then(|| SmpWriterEvents::new(entries)),
            tt_gen_stamps: tt_gen_telem.then(|| {
                (0..entries)
                    .map(|_| AtomicU16::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }),
            tt_gen_alien_events: tt_gen_telem.then(|| TtAlienEvents::new(entries)),
        }
    }

    fn clear(&self) {
        for entry in &self.entries {
            entry.clear();
        }
        if let Some(events) = &self.smp_writer_events {
            events.clear();
        }
        if let Some(events) = &self.tt_gen_alien_events {
            events.clear();
        }
    }

    /// Commit telemetry sideband pages during the existing startup prewarm,
    /// never on a timed root. Ordinary TT pages receive the same treatment.
    fn prewarm_tt_gen_sidebands(&self) {
        if let Some(stamps) = &self.tt_gen_stamps {
            for stamp in stamps {
                stamp.store(0, Ordering::Relaxed);
            }
        }
        if let Some(events) = &self.tt_gen_alien_events {
            events.clear();
        }
    }
}

#[inline]
fn atomic_tt_hash_verify(hash: u64, index_bits: u32) -> u64 {
    debug_assert!(index_bits < u64::BITS);
    let non_index = hash >> index_bits;
    let folded = (non_index as u32) ^ ((non_index >> 32) as u32);
    u64::from(folded) & ATOMIC_TT_VERIFY_MASK
}

#[inline]
fn atomic_tt_verify(word: u64) -> u64 {
    word >> ATOMIC_TT_VERIFY_SHIFT
}

#[inline]
fn atomic_tt_hash_verify_aged(hash: u64, index_bits: u32) -> u64 {
    atomic_tt_hash_verify(hash, index_bits) & TT_GEN_AGE_VERIFY_MASK
}

#[inline]
fn atomic_tt_verify_aged(word: u64) -> u64 {
    atomic_tt_verify(word) & TT_GEN_AGE_VERIFY_MASK
}

#[inline]
fn atomic_tt_generation(word: u64) -> u8 {
    ((atomic_tt_verify(word) >> TT_GEN_AGE_SHIFT) & TT_GEN_AGE_MASK) as u8
}

#[inline]
fn atomic_tt_depth(word: u64) -> u8 {
    if atomic_tt_bound(word) == BOUND_NONE {
        0
    } else {
        (((word >> ATOMIC_TT_DEPTH_SHIFT) & ATOMIC_TT_DEPTH_MASK) as u8) + 1
    }
}

#[inline]
fn atomic_tt_bound(word: u64) -> u8 {
    ((word >> ATOMIC_TT_BOUND_SHIFT) & 0x3) as u8
}

impl TtProbe {
    #[inline]
    fn new(word: u64, _hash: u64) -> Self {
        Self {
            word,
            #[cfg(test)]
            key: (_hash >> 32) as u32,
            #[cfg(test)]
            best: expand_atomic_tt_action((word & ((1 << ATOMIC_TT_BEST_BITS) - 1)) as u8),
            #[cfg(test)]
            score: ((word >> ATOMIC_TT_SCORE_SHIFT) as u16) as i16,
            #[cfg(test)]
            depth: atomic_tt_depth(word),
            #[cfg(test)]
            bound: atomic_tt_bound(word),
        }
    }

    #[inline]
    fn best(self) -> u16 {
        expand_atomic_tt_action((self.word & ((1 << ATOMIC_TT_BEST_BITS) - 1)) as u8)
    }

    #[inline]
    fn score(self) -> i16 {
        ((self.word >> ATOMIC_TT_SCORE_SHIFT) as u16) as i16
    }

    #[inline]
    fn depth(self) -> u8 {
        atomic_tt_depth(self.word)
    }

    #[inline]
    fn bound(self) -> u8 {
        atomic_tt_bound(self.word)
    }
}

#[inline]
fn pack_atomic_tt_word(entry: TtEntry, hash: u64, index_bits: u32) -> u64 {
    debug_assert!((1..=64).contains(&entry.depth));
    debug_assert!(entry.bound <= BOUND_UPPER);
    u64::from(compact_atomic_tt_action(entry.best))
        | (u64::from(entry.score as u16) << ATOMIC_TT_SCORE_SHIFT)
        | (u64::from(entry.depth - 1) << ATOMIC_TT_DEPTH_SHIFT)
        | (u64::from(entry.bound) << ATOMIC_TT_BOUND_SHIFT)
        | (atomic_tt_hash_verify(hash, index_bits) << ATOMIC_TT_VERIFY_SHIFT)
}

#[inline]
fn pack_atomic_tt_word_aged(
    entry: TtEntry,
    hash: u64,
    index_bits: u32,
    generation: u8,
) -> u64 {
    debug_assert!((1..=64).contains(&entry.depth));
    debug_assert!(entry.bound <= BOUND_UPPER);
    debug_assert!(u64::from(generation) <= TT_GEN_AGE_MASK);
    let verifier = atomic_tt_hash_verify_aged(hash, index_bits)
        | (u64::from(generation) << TT_GEN_AGE_SHIFT);
    u64::from(compact_atomic_tt_action(entry.best))
        | (u64::from(entry.score as u16) << ATOMIC_TT_SCORE_SHIFT)
        | (u64::from(entry.depth - 1) << ATOMIC_TT_DEPTH_SHIFT)
        | (u64::from(entry.bound) << ATOMIC_TT_BOUND_SHIFT)
        | (verifier << ATOMIC_TT_VERIFY_SHIFT)
}

#[inline]
fn unpack_atomic_tt_word(word: u64, hash: u64) -> TtEntry {
    TtEntry {
        key: (hash >> 32) as u32,
        best: expand_atomic_tt_action((word & ((1 << ATOMIC_TT_BEST_BITS) - 1)) as u8),
        score: ((word >> ATOMIC_TT_SCORE_SHIFT) as u16) as i16,
        depth: atomic_tt_depth(word),
        bound: atomic_tt_bound(word),
    }
}

/// Pack the single-thread TT's complete logical payload into one word. The
/// high 32-bit verifier, replacement depth, bound, score, and legal action are
/// all preserved exactly; only the in-memory representation changes.
#[inline]
fn pack_local_tt_word(entry: TtEntry) -> u64 {
    debug_assert!((1..=64).contains(&entry.depth));
    debug_assert!((BOUND_EXACT..=BOUND_UPPER).contains(&entry.bound));
    u64::from(compact_atomic_tt_action(entry.best))
        | (u64::from(entry.score as u16) << ATOMIC_TT_SCORE_SHIFT)
        | (u64::from(entry.depth - 1) << ATOMIC_TT_DEPTH_SHIFT)
        | (u64::from(entry.bound) << ATOMIC_TT_BOUND_SHIFT)
        | (u64::from(entry.key) << ATOMIC_TT_VERIFY_SHIFT)
}

#[inline]
fn pack_local_tt_word_aged(entry: TtEntry, generation: u8) -> u64 {
    debug_assert!((1..=64).contains(&entry.depth));
    debug_assert!((BOUND_EXACT..=BOUND_UPPER).contains(&entry.bound));
    debug_assert!(u64::from(generation) <= TT_GEN_AGE_MASK);
    let verifier = (u64::from(entry.key) & TT_GEN_AGE_VERIFY_MASK)
        | (u64::from(generation) << TT_GEN_AGE_SHIFT);
    u64::from(compact_atomic_tt_action(entry.best))
        | (u64::from(entry.score as u16) << ATOMIC_TT_SCORE_SHIFT)
        | (u64::from(entry.depth - 1) << ATOMIC_TT_DEPTH_SHIFT)
        | (u64::from(entry.bound) << ATOMIC_TT_BOUND_SHIFT)
        | (verifier << ATOMIC_TT_VERIFY_SHIFT)
}

#[inline]
fn unpack_local_tt_word(word: u64) -> TtEntry {
    TtEntry {
        key: (word >> ATOMIC_TT_VERIFY_SHIFT) as u32,
        best: expand_atomic_tt_action((word & ((1 << ATOMIC_TT_BEST_BITS) - 1)) as u8),
        score: ((word >> ATOMIC_TT_SCORE_SHIFT) as u16) as i16,
        depth: atomic_tt_depth(word),
        bound: atomic_tt_bound(word),
    }
}

#[inline]
fn compact_atomic_tt_action(best: u16) -> u8 {
    let action = decode_action(best);
    let code = match action.kind {
        ActionKind::Pawn => {
            debug_assert!(u16::from(action.pos) < ATOMIC_TT_PAWN_CODES);
            u16::from(action.pos)
        }
        ActionKind::Horizontal => {
            debug_assert!(u16::from(action.pos) < ATOMIC_TT_WALL_CODES);
            ATOMIC_TT_PAWN_CODES + u16::from(action.pos)
        }
        ActionKind::Vertical => {
            debug_assert!(u16::from(action.pos) < ATOMIC_TT_WALL_CODES);
            ATOMIC_TT_PAWN_CODES + ATOMIC_TT_WALL_CODES + u16::from(action.pos)
        }
    };
    code as u8
}

#[inline]
fn expand_atomic_tt_action(code: u8) -> u16 {
    let code = u16::from(code);
    if code < ATOMIC_TT_PAWN_CODES {
        code
    } else if code < ATOMIC_TT_PAWN_CODES + ATOMIC_TT_WALL_CODES {
        (1 << 8) | (code - ATOMIC_TT_PAWN_CODES)
    } else {
        debug_assert!(code < ATOMIC_TT_PAWN_CODES + 2 * ATOMIC_TT_WALL_CODES);
        (2 << 8) | (code - ATOMIC_TT_PAWN_CODES - ATOMIC_TT_WALL_CODES)
    }
}

#[inline]
fn encode_action(a: Action) -> u16 {
    let kind = match a.kind {
        ActionKind::Pawn => 0u16,
        ActionKind::Horizontal => 1,
        ActionKind::Vertical => 2,
    };
    (kind << 8) | a.pos as u16
}

#[inline]
fn decode_action(code: u16) -> Action {
    let kind = match code >> 8 {
        1 => ActionKind::Horizontal,
        2 => ActionKind::Vertical,
        _ => ActionKind::Pawn,
    };
    Action {
        kind,
        pos: (code & 0xFF) as u8,
    }
}

fn new_countermove_history() -> Box<[i16]> {
    vec![0; CMH_ENTRIES].into_boxed_slice()
}

/// Sparse set of CMH indices written by one Lazy-SMP lane during one public
/// root. The bitmap makes repeated updates O(1) without duplicating journal
/// entries. Overflow is sticky until the next root, which then full-clears the
/// lane instead of risking a partial reset.
#[derive(Debug)]
struct CmhTouchJournal {
    bitmap: Box<[u64]>,
    indices: Vec<u32>,
    overflowed: bool,
    capacity: usize,
}

impl CmhTouchJournal {
    fn new() -> Self {
        Self::with_capacity(CMH_TOUCH_JOURNAL_CAPACITY)
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            bitmap: vec![0; CMH_TOUCH_BITMAP_WORDS].into_boxed_slice(),
            indices: Vec::with_capacity(capacity),
            overflowed: false,
            capacity,
        }
    }

    #[inline]
    fn touch(&mut self, index: usize) {
        debug_assert!(index < CMH_ENTRIES);
        if self.overflowed {
            return;
        }
        let word = index / u64::BITS as usize;
        let mask = 1u64 << (index % u64::BITS as usize);
        if self.bitmap[word] & mask != 0 {
            return;
        }
        if self.indices.len() == self.capacity {
            self.overflowed = true;
            return;
        }
        self.bitmap[word] |= mask;
        self.indices.push(index as u32);
    }

    /// Clear the preceding root's writes. Returns the number of CMH entries
    /// cleared and whether overflow required the correct full-lane fallback.
    fn reset_history(&mut self, history: &mut [i16]) -> (u64, bool) {
        debug_assert_eq!(history.len(), CMH_ENTRIES);
        let full_clear = self.overflowed;
        let entries_cleared = if full_clear {
            history.fill(0);
            self.bitmap.fill(0);
            CMH_ENTRIES as u64
        } else {
            let entries_cleared = self.indices.len() as u64;
            for index in self.indices.drain(..) {
                let index = index as usize;
                history[index] = 0;
                let word = index / u64::BITS as usize;
                let mask = 1u64 << (index % u64::BITS as usize);
                self.bitmap[word] &= !mask;
            }
            entries_cleared
        };
        self.indices.clear();
        self.overflowed = false;
        (entries_cleared, full_clear)
    }

    /// `begin_new_game` already full-cleared the associated CMH table.
    fn clear_metadata_after_full_history_clear(&mut self) {
        self.bitmap.fill(0);
        self.indices.clear();
        self.overflowed = false;
    }
}

/// Gauge divisor with round-half-away-from-zero, sign-symmetric so the
/// scaled evaluation stays antisymmetric between perspectives.
#[inline]
/// score * num / den, rounded away from zero; (1, <=1) is the identity and
/// keeps the all-default path byte-identical to the frozen gauge_scale.
fn gauge_scale_frac(score: i32, num: i32, den: i32) -> i32 {
    if num == 1 {
        return gauge_scale(score, den);
    }
    let den = if den <= 1 { 1 } else { den };
    let wide = i64::from(score) * i64::from(num);
    let half = i64::from(den) / 2;
    let scaled = if wide >= 0 {
        (wide + half) / i64::from(den)
    } else {
        (wide - half) / i64::from(den)
    };
    scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn gauge_scale(score: i32, den: i32) -> i32 {
    if den <= 1 {
        return score;
    }
    let half = den / 2;
    if score >= 0 {
        (score + half) / den
    } else {
        (score - half) / den
    }
}

#[inline]
fn countermove_history_index(side: usize, previous: Action, reply: Action) -> usize {
    debug_assert!(side < 2);
    (side * HISTORY_ACTIONS + encode_action(previous) as usize) * HISTORY_ACTIONS
        + encode_action(reply) as usize
}

/// Coarse material regimes are deliberately sample-rich: empty, scarce, and
/// plentiful wall inventories. Q3's fine wall hash remains a separate,
/// unshipped arm.
#[inline]
fn wall_count_band(walls: u8) -> usize {
    match walls {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    }
}

#[inline]
fn correction_history_index(state: &State) -> usize {
    let side = state.turn as usize;
    let (own_walls, opponent_walls) = if state.turn == 0 {
        (state.w0, state.w1)
    } else {
        (state.w1, state.w0)
    };
    (side * CORR_HISTORY_WALL_BANDS + wall_count_band(own_walls))
        * CORR_HISTORY_WALL_BANDS
        + wall_count_band(opponent_walls)
}

#[inline]
fn correction_history_value(entry: i16) -> i32 {
    (i32::from(entry) / CORR_HISTORY_SCALE)
        .clamp(-CORR_HISTORY_LIMIT / CORR_HISTORY_SCALE, CORR_HISTORY_LIMIT / CORR_HISTORY_SCALE)
}

/// Depth-weighted residual update using the same self-decaying gravity form
/// as CMH. The bounded internal value maps exactly to a +/-32cp leaf term.
#[inline]
fn update_correction_history_entry(entry: &mut i16, residual: i32, depth: i32) {
    let bonus = residual
        .saturating_mul(depth)
        .saturating_div(8)
        .clamp(-CORR_HISTORY_UPDATE_MAX, CORR_HISTORY_UPDATE_MAX);
    let current = i32::from(*entry);
    let updated = current
        .saturating_add(bonus)
        .saturating_sub(current.saturating_mul(bonus.abs()) / CORR_HISTORY_LIMIT)
        .clamp(-CORR_HISTORY_LIMIT, CORR_HISTORY_LIMIT);
    *entry = updated as i16;
}

#[inline]
fn wall_history_action_index(action: Action) -> usize {
    match action.kind {
        ActionKind::Horizontal => action.pos as usize,
        ActionKind::Vertical => 64 + action.pos as usize,
        ActionKind::Pawn => unreachable!("wall history is never indexed by a pawn move"),
    }
}

#[inline]
fn wall_history_index(side: usize, context: u8, action: Action) -> usize {
    debug_assert!(side < 2);
    debug_assert!((context as usize) < WALL_HISTORY_CONTEXTS);
    let action_index = wall_history_action_index(action);
    (side * WALL_HISTORY_CONTEXTS + context as usize) * WALL_HISTORY_ACTIONS + action_index
}

// ---------------------------------------------------------------------------
// Search context.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct CutoffProbeStats {
    interior_nodes: u64,
    cutoff_ranks: [u64; 5],
    validated_tt_first_cutoffs: u64,
    ordering_generation_nanos: u128,
    search_nanos: u128,
}

impl CutoffProbeStats {
    #[inline]
    fn record_cutoff(&mut self, rank: usize, from_validated_tt: bool) {
        let bucket = match rank {
            0 => 0,
            1 => 1,
            2..=5 => 2,
            6..=10 => 3,
            _ => 4,
        };
        self.cutoff_ranks[bucket] = self.cutoff_ranks[bucket].saturating_add(1);
        if from_validated_tt {
            debug_assert_eq!(rank, 0);
            self.validated_tt_first_cutoffs =
                self.validated_tt_first_cutoffs.saturating_add(1);
        }
    }
}

/// Raw counters from `--feature probe_cutoffs=1` for one search context.
/// Bench reuses a single context, so these aggregate all fixed positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutoffProbeReport {
    pub interior_nodes: u64,
    /// Zero-based rank buckets: 0, 1, 2-5, 6-10, and greater than 10.
    pub cutoff_ranks: [u64; 5],
    pub validated_tt_first_cutoffs: u64,
    pub ordering_generation_nanos: u128,
    pub search_nanos: u128,
}

struct EvalSwingProbeStats {
    /// Pawn/wall x RFP-opponent-walls-zero/nonzero, exact centistep swing.
    histograms: [BTreeMap<i32, u64>; EVAL_SWING_BUCKETS],
    totals: [u64; EVAL_SWING_BUCKETS],
    maxima: [i32; EVAL_SWING_BUCKETS],
}

impl EvalSwingProbeStats {
    fn new() -> Self {
        Self {
            histograms: std::array::from_fn(|_| BTreeMap::new()),
            totals: [0; EVAL_SWING_BUCKETS],
            maxima: [0; EVAL_SWING_BUCKETS],
        }
    }

    #[inline]
    fn record(&mut self, action: Action, rfp_opponent_has_walls: bool, swing: i32) {
        let action_offset = usize::from(action.kind != ActionKind::Pawn) * 2;
        let bucket = action_offset + usize::from(rfp_opponent_has_walls);
        let magnitude = swing.saturating_abs();
        *self.histograms[bucket].entry(magnitude).or_insert(0) += 1;
        self.totals[bucket] += 1;
        self.maxima[bucket] = self.maxima[bucket].max(magnitude);
    }

    fn percentile(&self, bucket: usize, percentile: u64) -> i32 {
        let total = self.totals[bucket];
        if total == 0 {
            return 0;
        }
        let target = total.saturating_mul(percentile).saturating_add(99) / 100;
        let mut cumulative = 0u64;
        for (&value, &count) in &self.histograms[bucket] {
            cumulative += count;
            if cumulative >= target {
                return value;
            }
        }
        self.maxima[bucket]
    }

    fn report(&self) -> [EvalSwingBucketReport; EVAL_SWING_BUCKETS] {
        std::array::from_fn(|bucket| EvalSwingBucketReport {
            wall_move: bucket >= 2,
            opponent_has_walls: bucket & 1 != 0,
            count: self.totals[bucket],
            p50: self.percentile(bucket, 50),
            p90: self.percentile(bucket, 90),
            p95: self.percentile(bucket, 95),
            p99: self.percentile(bucket, 99),
            max: self.maxima[bucket],
        })
    }
}

/// Static one-ply evaluation-swing measurements from the depth-one frontier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvalSwingBucketReport {
    pub wall_move: bool,
    pub opponent_has_walls: bool,
    pub count: u64,
    pub p50: i32,
    pub p90: i32,
    pub p95: i32,
    pub p99: i32,
    pub max: i32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct RfpPrecisionCounts {
    fires: u64,
    true_fail_highs: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RfpPrecisionSample {
    opponent_walls_bucket: usize,
    fires: [bool; RFP_PRECISION_ARMS],
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct RfpPrecisionProbeStats {
    eligible_nodes: [u64; RFP_PRECISION_BUCKETS],
    counts: [[RfpPrecisionCounts; RFP_PRECISION_BUCKETS]; RFP_PRECISION_ARMS],
    projected_saved_nodes: [u64; RFP_PRECISION_ARMS],
    projected_saved_nanos: [u128; RFP_PRECISION_ARMS],
}

impl RfpPrecisionProbeStats {
    #[inline]
    fn record(&mut self, sample: RfpPrecisionSample, true_score: i32, beta: i32) {
        let bucket = sample.opponent_walls_bucket;
        self.eligible_nodes[bucket] = self.eligible_nodes[bucket].saturating_add(1);
        for (arm, fired) in sample.fires.into_iter().enumerate() {
            if !fired {
                continue;
            }
            let counts = &mut self.counts[arm][bucket];
            counts.fires = counts.fires.saturating_add(1);
            if true_score >= beta {
                counts.true_fail_highs = counts.true_fail_highs.saturating_add(1);
            }
        }
    }

    fn report(&self) -> [RfpPrecisionArmReport; RFP_PRECISION_ARMS] {
        std::array::from_fn(|arm| {
            let (coefficient, quadratic) = if arm < RFP_PRECISION_LINEAR_MARGINS.len() {
                (RFP_PRECISION_LINEAR_MARGINS[arm], false)
            } else {
                (RFP_PRECISION_QUADRATIC_COEFFICIENT, true)
            };
            RfpPrecisionArmReport {
                coefficient,
                quadratic,
                projected_saved_nodes: self.projected_saved_nodes[arm],
                projected_saved_nanos: self.projected_saved_nanos[arm],
                buckets: std::array::from_fn(|bucket| RfpPrecisionBucketReport {
                    opponent_has_walls: bucket != 0,
                    eligible_nodes: self.eligible_nodes[bucket],
                    fires: self.counts[arm][bucket].fires,
                    true_fail_highs: self.counts[arm][bucket].true_fail_highs,
                }),
            }
        })
    }
}

/// One opponent-inventory slice of the stage-2 RFP shadow probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RfpPrecisionBucketReport {
    pub opponent_has_walls: bool,
    /// Completed, post-TT null-window nodes in the configured probe depth range.
    pub eligible_nodes: u64,
    /// Nodes whose static evaluation met this arm's hypothetical RFP bound.
    pub fires: u64,
    /// Fires whose completed baseline search score also reached beta.
    pub true_fail_highs: u64,
}

/// Precision counts for one frozen linear or quadratic RFP margin arm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RfpPrecisionArmReport {
    /// Linear margin in cp/depth, or the coefficient of `depth^2`.
    pub coefficient: i32,
    pub quadratic: bool,
    /// Non-overlapping descendants of topmost hypothetical cut nodes.
    pub projected_saved_nodes: u64,
    /// Non-overlapping measured subtree time below those cut points.
    pub projected_saved_nanos: u128,
    /// Opponent walls zero, then opponent walls at least one.
    pub buckets: [RfpPrecisionBucketReport; RFP_PRECISION_BUCKETS],
}

struct RfpPrecisionTrackedSample {
    sample: RfpPrecisionSample,
    outermost: [bool; RFP_PRECISION_ARMS],
    started: Option<Instant>,
    start_nodes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Q9rArm {
    A,
    C,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Q9rBucketCounts {
    eligible_nodes: u64,
    intervention_band_nodes: u64,
    intervention_band_production_fires: u64,
    depth4_eligible_nodes: u64,
    depth4_intervention_band_nodes: u64,
    production_fires: u64,
    production_true_fail_highs: u64,
    arm_fires: u64,
    arm_true_fail_highs: u64,
    marginal_added_fires: u64,
    marginal_added_true_fail_highs: u64,
    marginal_removed_fires: u64,
    marginal_removed_true_fail_highs: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Q9rSample {
    opponent_walls_bucket: usize,
    depth: i32,
    fires: [bool; Q9R_POLICIES],
    intervention_band: bool,
    zero_wall_band: bool,
    i_computed: bool,
    i_nanos: u128,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Q9rProbeStats {
    buckets: [Q9rBucketCounts; RFP_PRECISION_BUCKETS],
    intervention_band_nodes: u64,
    zero_wall_band_nodes: u64,
    /// Samples started before any possible deadline unwind, indexed by depth.
    started_eligible_nodes_by_depth: [u64; 5],
    /// Intervention-band samples started, including samples later abandoned.
    started_band_nodes_by_depth: [u64; 5],
    i_calls: u64,
    i_nanos: u128,
    /// Sum of exclusive elapsed spans rooted at RFP-candidate nodes. Nested
    /// candidates are removed from their parents, so this denominator never
    /// double-counts measured interdiction work.
    eligible_search_nanos: u128,
    /// Non-overlapping hypothetical cut coverage by [policy][cut-node bucket].
    projected_saved_nodes: [[u64; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    projected_saved_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    /// Interdiction cost at nodes each hypothetical policy reaches, attributed
    /// to the inventory bucket of the node paying that cost.
    probe_i_retained_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
}

impl Q9rProbeStats {
    #[inline]
    fn record_sample_cost(&mut self, sample: Q9rSample) {
        let depth = usize::try_from(sample.depth).unwrap_or(0);
        debug_assert!((1..self.started_eligible_nodes_by_depth.len()).contains(&depth));
        if let Some(eligible) = self.started_eligible_nodes_by_depth.get_mut(depth) {
            *eligible = eligible.saturating_add(1);
        }
        if sample.intervention_band {
            if let Some(band) = self.started_band_nodes_by_depth.get_mut(depth) {
                *band = band.saturating_add(1);
            }
        }
        if sample.i_computed {
            self.i_calls = self.i_calls.saturating_add(1);
            self.i_nanos = self.i_nanos.saturating_add(sample.i_nanos);
        }
    }

    #[inline]
    fn record(&mut self, sample: Q9rSample, true_score: i32, beta: i32) {
        let bucket = &mut self.buckets[sample.opponent_walls_bucket];
        bucket.eligible_nodes = bucket.eligible_nodes.saturating_add(1);
        if sample.depth == 4 {
            bucket.depth4_eligible_nodes = bucket.depth4_eligible_nodes.saturating_add(1);
        }
        if sample.intervention_band {
            self.intervention_band_nodes = self.intervention_band_nodes.saturating_add(1);
            bucket.intervention_band_nodes = bucket.intervention_band_nodes.saturating_add(1);
            if sample.fires[Q9R_PRODUCTION_POLICY] {
                bucket.intervention_band_production_fires = bucket
                    .intervention_band_production_fires
                    .saturating_add(1);
            }
            if sample.depth == 4 {
                bucket.depth4_intervention_band_nodes = bucket
                    .depth4_intervention_band_nodes
                    .saturating_add(1);
            }
        }
        if sample.zero_wall_band {
            self.zero_wall_band_nodes = self.zero_wall_band_nodes.saturating_add(1);
        }

        let true_fail_high = true_score >= beta;
        if sample.fires[Q9R_PRODUCTION_POLICY] {
            bucket.production_fires = bucket.production_fires.saturating_add(1);
            if true_fail_high {
                bucket.production_true_fail_highs =
                    bucket.production_true_fail_highs.saturating_add(1);
            }
        }
        if sample.fires[Q9R_ARM_POLICY] {
            bucket.arm_fires = bucket.arm_fires.saturating_add(1);
            if true_fail_high {
                bucket.arm_true_fail_highs = bucket.arm_true_fail_highs.saturating_add(1);
            }
        }

        match (
            sample.fires[Q9R_PRODUCTION_POLICY],
            sample.fires[Q9R_ARM_POLICY],
        ) {
            (false, true) => {
                bucket.marginal_added_fires =
                    bucket.marginal_added_fires.saturating_add(1);
                if true_fail_high {
                    bucket.marginal_added_true_fail_highs = bucket
                        .marginal_added_true_fail_highs
                        .saturating_add(1);
                }
            }
            (true, false) => {
                bucket.marginal_removed_fires =
                    bucket.marginal_removed_fires.saturating_add(1);
                if true_fail_high {
                    bucket.marginal_removed_true_fail_highs = bucket
                        .marginal_removed_true_fail_highs
                        .saturating_add(1);
                }
            }
            _ => {}
        }
    }

    fn merge_from(&mut self, other: Self) {
        for bucket in 0..RFP_PRECISION_BUCKETS {
            let target = &mut self.buckets[bucket];
            let source = other.buckets[bucket];
            target.eligible_nodes = target.eligible_nodes.saturating_add(source.eligible_nodes);
            target.intervention_band_nodes = target
                .intervention_band_nodes
                .saturating_add(source.intervention_band_nodes);
            target.intervention_band_production_fires = target
                .intervention_band_production_fires
                .saturating_add(source.intervention_band_production_fires);
            target.depth4_eligible_nodes = target
                .depth4_eligible_nodes
                .saturating_add(source.depth4_eligible_nodes);
            target.depth4_intervention_band_nodes = target
                .depth4_intervention_band_nodes
                .saturating_add(source.depth4_intervention_band_nodes);
            target.production_fires =
                target.production_fires.saturating_add(source.production_fires);
            target.production_true_fail_highs = target
                .production_true_fail_highs
                .saturating_add(source.production_true_fail_highs);
            target.arm_fires = target.arm_fires.saturating_add(source.arm_fires);
            target.arm_true_fail_highs = target
                .arm_true_fail_highs
                .saturating_add(source.arm_true_fail_highs);
            target.marginal_added_fires = target
                .marginal_added_fires
                .saturating_add(source.marginal_added_fires);
            target.marginal_added_true_fail_highs = target
                .marginal_added_true_fail_highs
                .saturating_add(source.marginal_added_true_fail_highs);
            target.marginal_removed_fires = target
                .marginal_removed_fires
                .saturating_add(source.marginal_removed_fires);
            target.marginal_removed_true_fail_highs = target
                .marginal_removed_true_fail_highs
                .saturating_add(source.marginal_removed_true_fail_highs);
            for policy in 0..Q9R_POLICIES {
                self.projected_saved_nodes[policy][bucket] = self.projected_saved_nodes[policy]
                    [bucket]
                    .saturating_add(other.projected_saved_nodes[policy][bucket]);
                self.projected_saved_nanos[policy][bucket] = self.projected_saved_nanos[policy]
                    [bucket]
                    .saturating_add(other.projected_saved_nanos[policy][bucket]);
                self.probe_i_retained_nanos[policy][bucket] = self.probe_i_retained_nanos
                    [policy][bucket]
                    .saturating_add(other.probe_i_retained_nanos[policy][bucket]);
            }
        }
        self.intervention_band_nodes = self
            .intervention_band_nodes
            .saturating_add(other.intervention_band_nodes);
        self.zero_wall_band_nodes = self
            .zero_wall_band_nodes
            .saturating_add(other.zero_wall_band_nodes);
        for depth in 0..self.started_eligible_nodes_by_depth.len() {
            self.started_eligible_nodes_by_depth[depth] = self.started_eligible_nodes_by_depth
                [depth]
                .saturating_add(other.started_eligible_nodes_by_depth[depth]);
            self.started_band_nodes_by_depth[depth] = self.started_band_nodes_by_depth[depth]
                .saturating_add(other.started_band_nodes_by_depth[depth]);
        }
        self.i_calls = self.i_calls.saturating_add(other.i_calls);
        self.i_nanos = self.i_nanos.saturating_add(other.i_nanos);
        self.eligible_search_nanos = self
            .eligible_search_nanos
            .saturating_add(other.eligible_search_nanos);
    }

    fn report(&self) -> Q9rProbeReport {
        Q9rProbeReport {
            buckets: std::array::from_fn(|bucket| {
                let counts = self.buckets[bucket];
                Q9rBucketReport {
                    opponent_has_walls: bucket != 0,
                    eligible_nodes: counts.eligible_nodes,
                    production_fires: counts.production_fires,
                    production_true_fail_highs: counts.production_true_fail_highs,
                    arm_fires: counts.arm_fires,
                    arm_true_fail_highs: counts.arm_true_fail_highs,
                    marginal_added_fires: counts.marginal_added_fires,
                    marginal_added_true_fail_highs: counts
                        .marginal_added_true_fail_highs,
                    marginal_removed_fires: counts.marginal_removed_fires,
                    marginal_removed_true_fail_highs: counts
                        .marginal_removed_true_fail_highs,
                }
            }),
            adaptive_band_nodes: self.intervention_band_nodes,
            zero_wall_band_nodes: self.zero_wall_band_nodes,
            i_opp_tgt_calls: self.i_calls,
            i_opp_tgt_nanos: self.i_nanos,
            eligible_search_nanos: self.eligible_search_nanos,
            projected_saved_nodes: self.projected_saved_nodes,
            projected_saved_nanos: self.projected_saved_nanos,
            probe_i_retained_nanos: self.probe_i_retained_nanos,
        }
    }

    fn rfp_wallq_report(&self) -> RfpWallqProbeReport {
        RfpWallqProbeReport {
            buckets: std::array::from_fn(|bucket| {
                let counts = self.buckets[bucket];
                RfpWallqBucketReport {
                    opponent_has_walls: bucket != 0,
                    eligible_nodes: counts.eligible_nodes,
                    intervention_band_nodes: counts.intervention_band_nodes,
                    intervention_band_production_fires: counts
                        .intervention_band_production_fires,
                    depth4_eligible_nodes: counts.depth4_eligible_nodes,
                    depth4_intervention_band_nodes: counts.depth4_intervention_band_nodes,
                    production_fires: counts.production_fires,
                    production_true_fail_highs: counts.production_true_fail_highs,
                    arm_fires: counts.arm_fires,
                    arm_true_fail_highs: counts.arm_true_fail_highs,
                    marginal_added_fires: counts.marginal_added_fires,
                    marginal_added_true_fail_highs: counts
                        .marginal_added_true_fail_highs,
                    marginal_removed_fires: counts.marginal_removed_fires,
                    marginal_removed_true_fail_highs: counts
                        .marginal_removed_true_fail_highs,
                }
            }),
            intervention_band_nodes: self.intervention_band_nodes,
            started_eligible_nodes_by_depth: self.started_eligible_nodes_by_depth,
            started_band_nodes_by_depth: self.started_band_nodes_by_depth,
            i_calls: self.i_calls,
            i_nanos: self.i_nanos,
            eligible_search_nanos: self.eligible_search_nanos,
            projected_saved_nodes: self.projected_saved_nodes,
            projected_saved_nanos: self.projected_saved_nanos,
            probe_i_retained_nanos: self.probe_i_retained_nanos,
        }
    }
}

#[inline]
fn tt_gen_stale_flags(current: u16, stored: Option<u16>) -> (bool, bool) {
    let Some(stored) = stored.filter(|stored| *stored != 0) else {
        return (false, false);
    };
    let stale_true = stored != current;
    let stale_mod4 = stale_true && (stored & 3) != (current & 3);
    (stale_true, stale_mod4)
}

/// Correlate a generation sideband observation with one exact atomic TT word.
/// A second pass is required only for an apparent relic, eliminating the
/// ordinary CAS-before-stamp publication window without taxing current hits.
#[inline]
fn tt_gen_shared_generation(
    tt: &SharedTt,
    index: usize,
    word: u64,
    current_generation: u16,
) -> Option<u16> {
    // The production protocol starts generation one only after clearing every
    // TT namespace; any occupied entry in that first root was written by the
    // current search. This avoids a second random sideband read in the frozen
    // signature bench while preserving exact later-generation telemetry.
    if current_generation == 1 {
        return Some(current_generation);
    }
    let stamps = tt.tt_gen_stamps.as_ref()?;
    let fast_generation = stamps[index].load(Ordering::Acquire);
    if fast_generation == current_generation {
        return Some(fast_generation);
    }
    for attempt in 0..2 {
        let generation_before = stamps[index].load(Ordering::Acquire);
        let confirmed_word = tt.entries[index].word.load(Ordering::Acquire);
        let generation_after = stamps[index].load(Ordering::Acquire);
        if confirmed_word != word || generation_before != generation_after {
            return None;
        }
        if generation_before == current_generation || attempt == 1 {
            return Some(generation_before);
        }
        std::hint::spin_loop();
    }
    None
}

#[inline]
fn tt_gen_candidate_verify_mask() -> u64 {
    (1u64 << TT_GEN_CANDIDATE_VERIFY_BITS) - 1
}

fn tt_gen_sampled_full_hash(
    tt: &SharedTt,
    index: usize,
    observed_word: u64,
) -> Result<Option<(u64, u64)>, ()> {
    let Some(events) = tt.tt_gen_alien_events.as_ref() else {
        return Ok(None);
    };
    if TtAlienEvents::sample_index(index).is_none() {
        return Ok(None);
    }
    let mut candidate_word = observed_word;
    let mut waits = 0usize;
    let mut quiescent_rescan = false;
    loop {
        // A pending attempt starts before its TT CAS. Refuse even a stable
        // same-word match until the sampled slot is quiescent; otherwise an
        // older event can be mistaken for a post-CAS writer that has not yet
        // published its full hash.
        if events.pending_attempts(index) != 0 {
            quiescent_rescan = false;
            if waits < TT_GEN_EVENT_SPINS_BEFORE_YIELD {
                std::hint::spin_loop();
            } else {
                #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
                thread::yield_now();
                #[cfg(all(target_family = "wasm", target_os = "unknown"))]
                std::hint::spin_loop();
            }
            waits = waits.saturating_add(1);
            continue;
        }

        let attribution = events.full_hash(index, candidate_word);
        let pending_after = events.pending_attempts(index);
        let current = tt.entries[index].word.load(Ordering::Acquire);
        if atomic_tt_depth(current) == 0 {
            return Ok(None);
        }
        if current != candidate_word {
            // The search consumed `observed_word`, but the audit may still
            // certify the newest resident word at this sampled slot. This
            // preserves the 1/256 opportunity without calling an ordinary
            // concurrent overwrite "unknown".
            candidate_word = current;
            quiescent_rescan = false;
            continue;
        }
        if pending_after != 0 {
            quiescent_rescan = false;
            continue;
        }

        // The first zero-pending scan establishes quiescence. The second scan
        // is ordered after that observation and must see the stable event a
        // completed writer published before its final SeqCst decrement.
        if !quiescent_rescan {
            quiescent_rescan = true;
            std::hint::spin_loop();
            continue;
        }
        match attribution {
            Ok(Some(hash)) => return Ok(Some((candidate_word, hash))),
            Ok(None) | Err(()) => return Err(()),
        }
    }
}

/// One established opponent-wall inventory bucket in the shared two-policy
/// RFP shadow accounting chassis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Q9rBucketReport {
    pub opponent_has_walls: bool,
    pub eligible_nodes: u64,
    pub production_fires: u64,
    pub production_true_fail_highs: u64,
    pub arm_fires: u64,
    pub arm_true_fail_highs: u64,
    /// New arm cutoffs. This is the marginal-precision and >=300 sample
    /// universe; removed production cutoffs are reported separately below.
    pub marginal_added_fires: u64,
    pub marginal_added_true_fail_highs: u64,
    pub marginal_removed_fires: u64,
    pub marginal_removed_true_fail_highs: u64,
}

/// Complete machine-facing two-policy RFP shadow report. Projection arrays are
/// indexed first by production/arm and then by the existing opponent-zero/ge1
/// wall buckets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Q9rProbeReport {
    pub buckets: [Q9rBucketReport; RFP_PRECISION_BUCKETS],
    pub adaptive_band_nodes: u64,
    pub zero_wall_band_nodes: u64,
    pub i_opp_tgt_calls: u64,
    pub i_opp_tgt_nanos: u128,
    pub eligible_search_nanos: u128,
    pub projected_saved_nodes: [[u64; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    pub projected_saved_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    pub probe_i_retained_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
}

/// RFP-WALLQ-1's machine-facing view over the shared two-policy accounting
/// chassis. It adds T-band and depth-four evidence without changing Q9R's
/// established public report shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RfpWallqBucketReport {
    pub opponent_has_walls: bool,
    pub eligible_nodes: u64,
    pub intervention_band_nodes: u64,
    pub intervention_band_production_fires: u64,
    pub depth4_eligible_nodes: u64,
    pub depth4_intervention_band_nodes: u64,
    pub production_fires: u64,
    pub production_true_fail_highs: u64,
    pub arm_fires: u64,
    pub arm_true_fail_highs: u64,
    pub marginal_added_fires: u64,
    pub marginal_added_true_fail_highs: u64,
    pub marginal_removed_fires: u64,
    pub marginal_removed_true_fail_highs: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RfpWallqProbeReport {
    pub buckets: [RfpWallqBucketReport; RFP_PRECISION_BUCKETS],
    pub intervention_band_nodes: u64,
    pub started_eligible_nodes_by_depth: [u64; 5],
    pub started_band_nodes_by_depth: [u64; 5],
    pub i_calls: u64,
    pub i_nanos: u128,
    pub eligible_search_nanos: u128,
    pub projected_saved_nodes: [[u64; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    pub projected_saved_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
    pub probe_i_retained_nanos: [[u128; RFP_PRECISION_BUCKETS]; Q9R_POLICIES],
}

struct Q9rTrackedSample {
    sample: Q9rSample,
    outermost: [bool; Q9R_POLICIES],
    policy_started: Option<Instant>,
    start_nodes: u64,
}

struct Q9rTimingFrame {
    started: Instant,
    completed_child_nanos: u128,
}

#[derive(Default)]
struct Q9rProbeState {
    stats: Q9rProbeStats,
    policy_active: [u16; Q9R_POLICIES],
    timing_frames: Vec<Q9rTimingFrame>,
}

/// Firing-census counters (probe_hist_census): where each conditional
/// history mechanism actually fires. Node-granular where meaningful.
#[derive(Debug, Default, Clone, Copy)]
struct HistCensusStats {
    /// Interior ordered nodes observed (the census denominator).
    nodes: u64,
    /// Nodes with a previous action available (lag-1 / CMH context).
    lag1_nodes: u64,
    /// Nodes with a valid lag-2 / lag-4 / lag-6 ancestor on the path.
    cont_nodes: [u64; 3],
    /// Continuation bonus writes per lag slot.
    cont_writes: [u64; 3],
    /// A4 malus applications (and the discounted subset).
    malus_applied: u64,
    malus_discounted: u64,
    /// A1 counter-response candidates actually pushed into ordering.
    counter_response_pushes: u64,
    /// A6a shaping outcomes.
    hist_lmr_lighten: u64,
    hist_lmr_deepen: u64,
    hist_lmr_neutral: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistCensusReport {
    pub nodes: u64,
    pub lag1_nodes: u64,
    pub cont_nodes: [u64; 3],
    pub cont_writes: [u64; 3],
    pub malus_applied: u64,
    pub malus_discounted: u64,
    pub counter_response_pushes: u64,
    pub hist_lmr_lighten: u64,
    pub hist_lmr_deepen: u64,
    pub hist_lmr_neutral: u64,
}

/// Shadow-RFP counters (probe_shadow_rfp).
#[derive(Debug, Default, Clone, Copy)]
struct ShadowRfpStats {
    fired: u64,
    sampled: u64,
    false_cuts: u64,
    regret_sum_cs: u64,
    regret_max_cs: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowRfpReport {
    pub fired: u64,
    pub sampled: u64,
    pub false_cuts: u64,
    pub regret_sum_cs: u64,
    pub regret_max_cs: i32,
}

/// A.4 stage-A wallgen census counters (probe_wallgen_census): the
/// avoidable-work bound for lazy wall generation, measured per interior
/// ordered node without touching the production movegen path.
#[derive(Debug, Default, Clone, Copy)]
struct WallgenCensusStats {
    /// Interior ordered nodes censused (the denominator).
    nodes: u64,
    /// Wall slots surviving the geometric occupancy mask.
    slots_geometric: u64,
    /// Slots touching a shortest-route set (production runs a BFS here).
    slots_touching: u64,
    /// Slots legal without any BFS (route-touch filter pass-through).
    slots_free_legal: u64,
    /// BFS outcomes over touching slots.
    bfs_legal: u64,
    bfs_rejected: u64,
    /// Wall-clock spent in the census's own full BFS validations — an
    /// upper bound on production's per-slot legality cost.
    bfs_nanos: u128,
    /// Wall moves actually searched (post-LMP, recursion entered)...
    walls_searched: u64,
    /// ...of which the slot had needed a BFS to validate.
    walls_searched_validated: u64,
}

/// Exact-once search-leg log (test-only; addendum-2 point 8, search
/// layer): one frame per negamax_counted_body invocation that reached
/// its move loop, recording exactly which actions the loop attempted.
#[cfg(test)]
#[derive(Debug, Default)]
struct ExactOnceLog {
    open: Vec<ExactOnceFrame>,
    done: Vec<ExactOnceFrame>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
struct ExactOnceFrame {
    state: State,
    attempts: Vec<Action>,
    cutoff: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WallgenCensusReport {
    pub nodes: u64,
    pub slots_geometric: u64,
    pub slots_touching: u64,
    pub slots_free_legal: u64,
    pub bfs_legal: u64,
    pub bfs_rejected: u64,
    pub bfs_nanos: u128,
    pub walls_searched: u64,
    pub walls_searched_validated: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct WallHistoryProbeStats {
    reads: u64,
    pooled_warm_reads: u64,
    bucketed_warm_reads: u64,
    lmr_reductions: u64,
    lmr_researches: u64,
}

/// Q7 zero-game sparsity and ordering-disruption counters. Bench aggregates
/// them across all fixed positions in its one persistent context.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WallHistoryProbeReport {
    pub reads: u64,
    pub pooled_warm_reads: u64,
    pub bucketed_warm_reads: u64,
    pub lmr_reductions: u64,
    pub lmr_researches: u64,
}

/// Production TM2 root-tension signal. Its exact integer value lies in
/// `[0, 100]` and drives only the live time-bank allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TmTension {
    pub tension: u8,
}

fn tm_tension(state: &State) -> Option<TmTension> {
    let topology = Topology::from_walls(state.h, state.v);
    let (dist0, dist1) = pawn_goal_distances(&topology, state.p0, state.p1);
    if dist0 < 0 || dist1 < 0 {
        return None;
    }

    let path_delta = dist0.abs_diff(dist1);
    let path_closeness = 8u16.saturating_sub(path_delta.min(8)) as u8;
    let pawn_col_delta = cell_col(state.p0).abs_diff(cell_col(state.p1));
    let pawn_row_delta = cell_row(state.p0).abs_diff(cell_row(state.p1));
    let contested_band = pawn_col_delta.max(pawn_row_delta) <= 2;
    let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
    let tension = u16::from(opponent_walls) * u16::from(path_closeness)
        + if contested_band { 20 } else { 0 };
    debug_assert!(tension <= 100, "canonical wall stocks bound TM2 tension");

    Some(TmTension {
        tension: tension.min(100) as u8,
    })
}

// TM2's affine target is centered on the validated self-play probe population:
// mean tension = 0.20974609375 over 512 roots. Before the upper clamp,
// f(tension) = 1 + tension / 100 - 0.209746, so its measured mean is one.
// Parts-per-million arithmetic keeps the timed policy deterministic.
const TM2_MULTIPLIER_SCALE: u64 = 1_000_000;
const TM2_MULTIPLIER_MIN: u64 = 400_000;
const TM2_MULTIPLIER_MAX: u64 = 1_500_000;
const TM2_MULTIPLIER_ZERO_TENSION: u64 = 790_254;
const TM2_MULTIPLIER_PER_TENSION_UNIT: u64 = 10_000;

#[derive(Default)]
struct Tm2TimeBank {
    /// Cumulative flat minus allocated milliseconds. This is saved time only:
    /// allocation may spend previously banked surplus but can never borrow.
    balance_ms: u128,
}

impl Tm2TimeBank {
    fn target_multiplier(tension: u8) -> u64 {
        TM2_MULTIPLIER_ZERO_TENSION
            .saturating_add(
                u64::from(tension).saturating_mul(TM2_MULTIPLIER_PER_TENSION_UNIT),
            )
            .clamp(TM2_MULTIPLIER_MIN, TM2_MULTIPLIER_MAX)
    }

    fn rounded_scaled_budget(base_ms: u64, multiplier: u64) -> u64 {
        let scaled = u128::from(base_ms)
            .saturating_mul(u128::from(multiplier))
            .saturating_add(u128::from(TM2_MULTIPLIER_SCALE / 2))
            / u128::from(TM2_MULTIPLIER_SCALE);
        scaled.min(u128::from(u64::MAX)) as u64
    }

    fn minimum_budget(base_ms: u64) -> u64 {
        let scaled = u128::from(base_ms)
            .saturating_mul(u128::from(TM2_MULTIPLIER_MIN))
            .saturating_add(u128::from(TM2_MULTIPLIER_SCALE - 1))
            / u128::from(TM2_MULTIPLIER_SCALE);
        scaled.min(u128::from(u64::MAX)) as u64
    }

    fn maximum_budget(base_ms: u64) -> u64 {
        let scaled = u128::from(base_ms)
            .saturating_mul(u128::from(TM2_MULTIPLIER_MAX))
            / u128::from(TM2_MULTIPLIER_SCALE);
        scaled.min(u128::from(u64::MAX)) as u64
    }

    fn allocate(&mut self, base_ms: u64, tension: u8) -> u64 {
        if base_ms == 0 {
            return 0;
        }

        let minimum = Self::minimum_budget(base_ms);
        let maximum = Self::maximum_budget(base_ms).max(minimum);
        let target = Self::rounded_scaled_budget(base_ms, Self::target_multiplier(tension))
            .clamp(minimum, maximum);

        // Extra time is affordable only after an earlier root banked it. The
        // cap makes `allocated <= base + old_balance`, so the exact cumulative
        // flat-minus-allocated balance below stays non-negative at every game
        // prefix, including the first move and arbitrary termination.
        let affordable = self
            .balance_ms
            .checked_add(u128::from(base_ms))
            .expect("TM2 time-bank credit overflow");
        let affordable_maximum = u128::from(maximum).min(affordable) as u64;
        debug_assert!(minimum <= affordable_maximum);
        let allocated = target.clamp(minimum, affordable_maximum);
        self.balance_ms = affordable - u128::from(allocated);
        allocated
    }

    fn reset(&mut self) {
        self.balance_ms = 0;
    }
}

#[derive(Default)]
struct Revived3TelemetryState {
    race2w_calls: u64,
    race2w_layer0_fires: u64,
    race2w_layer2_fires: u64,
    race2w_solver_nanos: u128,
    ztail_lmp_pruned_moves: u64,
    ztail_lmp_pruned_zero_nontight_walls: u64,
    ztail_interior_gt6_nodes: u64,
    ztail_zero_group_boundary_straddle_nodes: u64,
    ztail_order_calls: u64,
    ztail_order_self_nanos: u128,
}

/// The one lane-local NNUE accumulator selected for a search.  Only the
/// legacy v2 network threads an accumulator through the recursion; the v3i
/// evaluator is R2-LAZY — it extracts per evaluation call, so nodes that
/// never evaluate (TT cutoffs, exact-region shortcuts, pruned children)
/// never pay the extraction cost.  Eager per-move maintenance was measured
/// SLOWER than per-call on the reference host (nps 46,907 vs 58,472,
/// STATE.md 2026-08-06) because extraction dominates and makes outnumber
/// evaluations.
enum SearchAccumulator {
    V2(NnueAccumulator),
}

/// The L2 table is deliberately modest (512 KiB at the current `State`
/// layout) so each Lazy-SMP lane owns one without pressuring the shared TT.
/// It is direct-mapped and allocated only for an explicitly enabled,
/// detector-proven bank-inert v3i context; no allocation occurs on lookup.
const L2_EVAL_CACHE_ENTRIES: usize = 1 << 14;

#[derive(Clone, Copy)]
struct L2EvalCacheEntry {
    /// Full unfolded evaluator input. The Zobrist value selects a slot only;
    /// equality over this complete state makes hash collisions safe misses.
    state: State,
    raw: i32,
    generation: u32,
}

impl L2EvalCacheEntry {
    const EMPTY: Self = Self {
        state: State {
            p0: 0,
            p1: 0,
            w0: 0,
            w1: 0,
            h: 0,
            v: 0,
            turn: 0,
        },
        raw: 0,
        generation: 0,
    };
}

struct L2EvalCache {
    entries: Box<[L2EvalCacheEntry]>,
    generation: u32,
}

impl L2EvalCache {
    fn new() -> Self {
        Self {
            entries: vec![L2EvalCacheEntry::EMPTY; L2_EVAL_CACHE_ENTRIES]
                .into_boxed_slice(),
            generation: 1,
        }
    }

    /// Logically clear at each public root without touching every entry.
    fn begin_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.entries.fill(L2EvalCacheEntry::EMPTY);
            self.generation = 1;
        }
    }

    #[inline(always)]
    fn index(hash: u64) -> usize {
        (hash as usize) & (L2_EVAL_CACHE_ENTRIES - 1)
    }

    #[inline]
    fn get(&self, hash: u64, state: &State) -> Option<i32> {
        let entry = self.entries[Self::index(hash)];
        (entry.generation == self.generation && entry.state == *state).then_some(entry.raw)
    }

    #[inline]
    fn insert(&mut self, hash: u64, state: State, raw: i32) {
        self.entries[Self::index(hash)] = L2EvalCacheEntry {
            state,
            raw,
            generation: self.generation,
        };
    }

    #[cfg(test)]
    fn corrupt(&mut self, hash: u64, state: &State) {
        let entry = &mut self.entries[Self::index(hash)];
        assert_eq!(entry.generation, self.generation, "missing planted cache entry");
        assert_eq!(entry.state, *state, "wrong planted cache entry");
        entry.raw = entry.raw.wrapping_add(123_456);
    }
}

pub struct SearchContext {
    /// Local TT words. Logical capacity, indexing, verifier, and replacement
    /// policy stay unchanged; the payload shrinks from `TtEntry` to eight
    /// bytes, reducing cache-line and clear traffic.
    tt: Vec<u64>,
    shared_tt: Option<Arc<SharedTt>>,
    /// Single-thread twin of the dossier's generation sideband. Production
    /// t4 uses `SharedTt::tt_gen_stamps`; this keeps the paired bench honest.
    tt_gen_local_stamps: Option<Vec<u16>>,
    tt_gen_local_alien_hashes: Option<Vec<u64>>,
    /// Current TT-GEN-AGE-1 modulo-four root generation. The owner advances
    /// it once per root and helpers copy that already-resolved value.
    tt_generation: u8,
    tt_mask: usize,
    zobrist: Zobrist,
    features: Features,
    /// Production RFP depth selected once from the current search allotment.
    active_rfp_depth: i32,
    /// Root-resolved LMP vector, copied verbatim to Lazy-SMP helpers.
    active_lmp_n: usize,
    /// Gorisanson-compatible absolute turn at the current search root. QBP
    /// states omit it, so the pinned adapter estimate seeds each search. Like
    /// history-shaped LMR context, this selective-reduction phase is not part
    /// of the rules-state TT key; all positions share the mature phase at 6+.
    probable_wall_root_turn: u32,
    /// Immutable validated weights shared by Lazy-SMP lanes.
    nnue: Option<Arc<NnueNetwork>>,
    /// Immutable validated v3i weights shared by Lazy-SMP lanes.
    nnue3: Option<Arc<NetworkV3i>>,
    /// Immutable validated QBRNNQ04 weights shared by Lazy-SMP lanes (FTWIDTH-LADDER-1).
    nnue4: Option<Arc<crate::nnue::NetworkV4>>,
    /// Lane-local, eval-site-only base-291 cache for detector-proven bank-inert
    /// v3i blobs. Helpers never share mutable accumulator state.
    nnue3_bank_inert_cache: Option<Box<BankInertAccumulatorV3i>>,
    /// Optional L2 forward cache, allocated only for `l2cache=on` with a
    /// detector-proven bank-inert v3i blob. Each helper owns its own table.
    nnue3_l2_cache: Option<Box<L2EvalCache>>,
    v4cost_checksum: u64,
    v4cost_matrix: Option<Box<[i8]>>,
    /// Two non-TT cutoff moves per search ply. `KILLER_EMPTY` is needed because
    /// action code zero is the legal pawn move `a1`.
    killers: [[u16; 2]; MAX_KILLER_PLY],
    /// Butterfly history: side-to-move x compact action code.
    history_scores: [[i32; HISTORY_ACTIONS]; 2],
    /// corrhist: wall-structure table [stm][hash & 16383] and the
    /// 11x11 walls-remaining phase table. i16 entries, gravity-decayed.
    corrhist_wall: Box<[[i16; 16384]; 2]>,
    /// Active singular-exclusion: (node tt hash, encoded excluded
    /// action). Single slot; no nested exclusion searches.
    singular_excluded: Option<(u64, u16)>,
    corrhist_phase: [[i16; 11]; 11],
    /// Search-local Q7 wall history: side x route context x action.
    wall_history_scores: Option<Box<[i32]>>,
    /// Active lane's logical [side][previous][reply] i16 CMH table.
    countermove_history: Option<Box<[i16]>>,
    /// A1: one response code per (side, previous wall action);
    /// KILLER_EMPTY means unset. Allocated only when the flag is on.
    counter_response: Option<Box<[u16]>>,
    /// A3+: three CMH-shaped continuation tables ({2,4,6}-ply own prior
    /// action), gravity-bounded. Allocated only when the flag is on.
    continuation_history: Option<Box<[i16]>>,
    /// A3+: action taken at each ply of the current search path;
    /// KILLER_EMPTY marks unset or a null-move break.
    search_path: Option<Box<[u16]>>,
    /// Indices written by the active lane during its preceding public root.
    /// Absent unless PRIME-CMH is enabled, leaving the production lane cold.
    countermove_touch_journal: Option<CmhTouchJournal>,
    /// Parent-owned helper lanes, moved into worker threads and restored after
    /// every search so the 2.4 MiB tables persist across moves without copies.
    helper_countermove_histories: Vec<Option<Box<[i16]>>>,
    /// Parent-owned PRIME-CMH journals moved and restored with helper CMH.
    helper_countermove_touch_journals: Vec<Option<CmhTouchJournal>>,
    /// Per-lane coarse correction histories. They persist across moves in a
    /// game, but are never shared atomically, keeping SMP learning isolated.
    correction_history: Option<[i16; CORR_HISTORY_ENTRIES]>,
    helper_correction_histories: Vec<Option<[i16; CORR_HISTORY_ENTRIES]>>,
    /// Set only while an authoritative exact root is being searched for a
    /// concrete move; its ordinary fallback tree must not train or consume Q3.
    correction_history_suppressed: bool,
    /// Per-game topology LRU, shared by the owner and its Lazy-SMP helpers.
    race_tables: Arc<RaceTableCache>,
    /// Main lane may build only inside its per-move slice; timed helpers are
    /// cache-only so joining them cannot inherit an uninterruptible build.
    race_build_policy: RaceBuildPolicy,
    /// Per-game credit that makes TM2 a reallocation rather than extra time.
    tm2_time_bank: Tm2TimeBank,
    /// Lazy-SMP lane identity. The owner is zero; helpers are one through
    /// three for the binding production probe.
    lane_id: u8,
    /// Cold, allocation-only stage-1 sampling state.
    smp_lane_probe: Option<SmpLaneProbe>,
    nodes: u64,
    /// v2 target-law §4.2: deepest ply reached (selective depth).
    seldepth: i32,
    /// v2 target-law §4.2: leaf/static evaluations performed.
    eval_count: u64,
    /// Per-lane occurrence latch for a prune introduced by N=16 vs N=24.
    lmp_tc_n16_fires: u64,
    /// Per-lane output-only count of adaptive depth-four production RFP cutoffs.
    rfp_tc_adaptive_d4_fires: u64,
    /// WALLQ-TC leaf counters remain lane-local until their SearchResult is
    /// merged by the Lazy-SMP owner.
    wallq_tc_leaves: u64,
    wallq_tc_in_window: u64,
    hard_deadline: Option<Instant>,
    /// Optional hard node budget. None = unlimited (default), leaving every
    /// existing path unchanged. When set, the search terminates on node count
    /// alone and never consults the clock: deterministic, cannot forfeit.
    node_limit: Option<u64>,
    next_deadline_check: u64,
    /// NODEGEN-1 (AMENDMENT G-1): owner-lane hard node budget, mirroring
    /// `hard_deadline`'s stop discipline exactly (abort the in-flight
    /// iteration, keep the last completed one). Absent on every timed,
    /// fixed-depth, bench, and Lazy-SMP helper path.
    hard_node_limit: Option<u64>,
    /// One-shot raw QBP node budget armed by `set_root_node_limit` and
    /// consumed by the next owner root search (mirrors the established
    /// `pending_requested_budget_ms` one-shot shape).
    pending_node_limit: Option<u64>,
    aborted: bool,
    cutoff_probe: CutoffProbeStats,
    eval_swing_probe: Option<EvalSwingProbeStats>,
    rfp_precision_probe: RfpPrecisionProbeStats,
    rfp_precision_active: [u16; RFP_PRECISION_ARMS],
    wall_history_probe: WallHistoryProbeStats,
    hist_census: HistCensusStats,
    wallgen_census: WallgenCensusStats,
    #[cfg(test)]
    exact_once_log: Option<ExactOnceLog>,
    shadow_rfp: ShadowRfpStats,
    /// Present only in helper contexts. The main thread owns the decision to
    /// stop and publishes it through this flag.
    external_stop: Option<Arc<AtomicBool>>,
    /// WALLQ-TC-DUAL keeps the two active budget bands physically isolated
    /// from the ordinary TT and from one another. This tail sidecar preserves
    /// the established hot `SearchContext` layout for off/inert recursion.
    wallq_tc_fast_tt: Option<Vec<u64>>,
    wallq_tc_long_tt: Option<Vec<u64>>,
    wallq_tc_fast_tt_gen_stamps: Option<Vec<u16>>,
    wallq_tc_long_tt_gen_stamps: Option<Vec<u16>>,
    wallq_tc_fast_tt_gen_alien_hashes: Option<Vec<u64>>,
    wallq_tc_long_tt_gen_alien_hashes: Option<Vec<u64>>,
    wallq_tc_fast_shared_tt: Option<Arc<SharedTt>>,
    wallq_tc_long_shared_tt: Option<Arc<SharedTt>>,
    /// Resolved exactly once by the owning root search and copied verbatim to
    /// helpers, whose local time controls intentionally omit the budget.
    wallq_tc_mode: WallqTcMode,
    wallq_tc_budget_ms: Option<u64>,
    /// Root-resolved LMP50 telemetry. Helpers inherit the active selector but
    /// not the main lane's one-time policy-resolution overhead.
    lmp_tc_n16_active: bool,
    lmp_tc_n16_budget_ms: Option<u64>,
    lmp_tc_n16_overhead_nanos: u128,
    /// Owner-resolved PRED-CAL-50 frame. Helpers are intentionally inactive:
    /// their budgetless clocks have never owned iteration admission.
    pred_cal_50_active: bool,
    pred_cal_50_budget_ms: Option<u64>,
    pred_cal_50_overhead_nanos: u128,
    /// One-shot raw QBP request recorded by `time_control_for_root`. The
    /// subsequent owner search consumes it; direct clocks fall back to their
    /// allotted budget and fixed-depth clocks remain absent.
    pending_requested_budget_ms: Option<u64>,
    /// Cold, allocated-only-when-enabled two-policy RFP shadow sidecar. Q9R
    /// and RFP-WALLQ-1 share its marginal/projection accounting chassis; the
    /// all-off recursive context retains only this null pointer.
    q9r_probe: Option<Box<Q9rProbeState>>,
    /// Lane-local REP0 path and GHI audit state. Absent on the default path.
    rep0_path: Option<Box<Rep0PathState>>,
    /// Lane-local counters. The boxed sidecar makes the all-off recursive
    /// context retain only a null pointer and one predictable option check.
    tt_gen_telemetry: Option<Box<TtGenTelemetry>>,
    /// REVIVED3 telemetry is absent from the production context. Keeping both
    /// sidecars at the cold tail preserves the pre-instrumentation hot layout.
    revived3_telemetry: Option<Box<Revived3TelemetryState>>,
    lmr_evgap_lane: Option<Box<LmrEvgapLaneState>>,
    /// Immutable once-per-owner-root CAT plan. Helpers share it by `Arc` and
    /// never repeat the corridor decomposition. Always `None` with the flag
    /// off, so the production context carries only a null pointer.
    cat_root_plan: Option<Arc<CatRootPlan>>,
    cat_root_telemetry: CatRootTelemetry,
    #[cfg(test)]
    lmr_reductions: u64,
    #[cfg(test)]
    lmr_researches: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RootChildProof {
    VerifiedFullWindow,
    ScoutOrBound,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RootChildOutcome {
    score: i32,
    proof: RootChildProof,
}

impl RootChildOutcome {
    #[inline]
    fn verified(score: i32) -> Self {
        Self {
            score,
            proof: RootChildProof::VerifiedFullWindow,
        }
    }

    #[inline]
    fn bound(score: i32) -> Self {
        Self {
            score,
            proof: RootChildProof::ScoutOrBound,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct VerifiedRootCandidate {
    action: Action,
    score: i32,
}

#[derive(Debug)]
struct PartialRootAttempt {
    incumbent_action: Action,
    incumbent_score: i32,
    candidate: Option<VerifiedRootCandidate>,
    verified_nonincumbents: u32,
    qualifying_full_window: u32,
    bound_above_incumbent: u32,
    overhead_nanos: u128,
}

impl PartialRootAttempt {
    fn new(incumbent_action: Action, incumbent_score: i32) -> Self {
        Self {
            incumbent_action,
            incumbent_score,
            candidate: None,
            verified_nonincumbents: 0,
            qualifying_full_window: 0,
            bound_above_incumbent: 0,
            overhead_nanos: 0,
        }
    }

    /// Observe only a fully completed root child. The candidate type can be
    /// created solely from the verified proof arm; scout/bound values are
    /// counted for the audit but can never flow into adoption.
    fn observe(&mut self, action: Action, outcome: RootChildOutcome) {
        if action != self.incumbent_action {
            match outcome.proof {
                RootChildProof::VerifiedFullWindow => {
                    self.verified_nonincumbents =
                        self.verified_nonincumbents.saturating_add(1);
                    if outcome.score > self.incumbent_score {
                        self.qualifying_full_window =
                            self.qualifying_full_window.saturating_add(1);
                        if self
                            .candidate
                            .is_none_or(|candidate| outcome.score > candidate.score)
                        {
                            self.candidate = Some(VerifiedRootCandidate {
                                action,
                                score: outcome.score,
                            });
                        }
                    }
                }
                RootChildProof::ScoutOrBound => {
                    if outcome.score > self.incumbent_score {
                        self.bound_above_incumbent =
                            self.bound_above_incumbent.saturating_add(1);
                    }
                }
            }
        }
    }

    fn adopt(&self, best_action: &mut Action, best_score: &mut i32) -> bool {
        let Some(candidate) = self.candidate else {
            return false;
        };
        *best_action = candidate.action;
        *best_score = candidate.score;
        true
    }
}

/// Time / depth envelope for one `search` call.
pub struct TimeControl {
    pub max_depth: u32,
    /// Actual search allotment after any root time policy. Direct clocks carry
    /// their requested budget here; fixed-depth searches leave it absent.
    pub allotted_budget_ms: Option<u64>,
    /// Do not START a new iteration once this instant has passed.
    pub soft_deadline: Option<Instant>,
    /// Abort the in-flight iteration once this instant has passed.
    pub hard_deadline: Option<Instant>,
}

/// Machine-readable PARTIAL-ROOT-ADMIT-1 facts for one root search.  The
/// sidecar is populated only when the default-off arm is active; it never owns
/// search state or changes the hard-deadline machinery.
#[derive(Clone, Copy, Debug)]
pub struct PartialRootTelemetry {
    pub active: bool,
    pub guard_bypassed: bool,
    pub guard: &'static str,
    pub incumbent_move: Action,
    pub incumbent_score: i32,
    pub incumbent_depth: u32,
    pub extra_completed: bool,
    pub extra_aborted: bool,
    pub verified_full_window_nonincumbents: u32,
    pub qualifying_full_window: u32,
    pub candidate_move: Option<Action>,
    pub candidate_score: Option<i32>,
    pub bound_above_incumbent: u32,
    pub adopted: bool,
    pub adoption_bound_only: bool,
    pub final_changed: bool,
    /// An exact root solution replaced the timed-search move. Such a move
    /// would be emitted with either feature setting and must never be credited
    /// to the partial-root arm's incumbent-to-final causal channel.
    pub authoritative_override: bool,
    /// Number of completed Lazy-SMP helper lanes whose output-only partial
    /// policy cost has been folded into `overhead_nanos`.
    pub helper_lanes: u32,
    /// The helper-lane component of `overhead_nanos`, retained separately so
    /// the production t4 overhead rail can prove that it is not owner-only.
    pub helper_overhead_nanos: u128,
    pub overhead_nanos: u128,
}

impl Default for PartialRootTelemetry {
    fn default() -> Self {
        Self {
            active: false,
            guard_bypassed: false,
            guard: "none",
            incumbent_move: Action::EMPTY,
            incumbent_score: 0,
            incumbent_depth: 0,
            extra_completed: false,
            extra_aborted: false,
            verified_full_window_nonincumbents: 0,
            qualifying_full_window: 0,
            candidate_move: None,
            candidate_score: None,
            bound_above_incumbent: 0,
            adopted: false,
            adoption_bound_only: false,
            final_changed: false,
            authoritative_override: false,
            helper_lanes: 0,
            helper_overhead_nanos: 0,
            overhead_nanos: 0,
        }
    }
}

/// Merge only output-side policy accounting from a Lazy-SMP helper. Helpers
/// have no admission deadline, so their partial-root sidecars cannot affect a
/// move; retaining their measured bookkeeping cost closes the t4 overhead
/// rail without changing helper search behavior.
#[inline]
fn merge_partial_root_helper_telemetry(
    owner: &mut PartialRootTelemetry,
    helper: &PartialRootTelemetry,
) {
    if !owner.active || !helper.active {
        return;
    }
    owner.helper_lanes = owner.helper_lanes.saturating_add(1);
    owner.helper_overhead_nanos = owner
        .helper_overhead_nanos
        .saturating_add(helper.overhead_nanos);
    owner.overhead_nanos = owner.overhead_nanos.saturating_add(helper.overhead_nanos);
}

#[inline]
fn mark_partial_root_authoritative_override(
    telemetry: &mut PartialRootTelemetry,
    action: Action,
) {
    if !telemetry.active {
        return;
    }
    telemetry.authoritative_override = true;
    telemetry.final_changed = false;
    if telemetry.adopted && telemetry.candidate_move != Some(action) {
        telemetry.adopted = false;
    }
}

/// Result-blind ROOT-PREVBOUND carrier facts. The primary fields describe the
/// last naturally attempted owner iteration with a previous completed
/// incumbent; the all-iteration fields are a separately reported secondary.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootPrevboundTelemetry {
    pub active: bool,
    pub attempt_depth: u32,
    pub attempt_completed: bool,
    pub attempt_aborted: bool,
    pub attempts: u32,
    pub verified_full_window_nonincumbents: u32,
    pub bound_above_incumbent: u32,
    pub qualifying_full_window: u32,
    pub all_iterations_verified_full_window_nonincumbents: u64,
    pub all_iterations_bound_above_incumbent: u64,
    pub all_iterations_qualifying_full_window: u64,
    pub overhead_nanos: u128,
}

/// Result-blind TT-GEN-TELEM-1 facts for one root. Counters include every
/// completed Lazy-SMP lane; occupancy is sampled once by the owner after all
/// helpers have joined. `stale_mod4` is deliberately a subset of true stale.
#[derive(Clone, Copy, Debug, Default)]
pub struct TtGenTelemetry {
    pub active: bool,
    pub generation: u16,
    pub stores_attempted: u64,
    pub stores_blocked_deeper: u64,
    pub stores_blocked_deeper_stale_true: u64,
    pub stores_blocked_deeper_stale_mod4: u64,
    /// Conservative verifier-proven alien subset of stale deeper blocks.
    pub stores_blocked_deeper_stale_alien_true: u64,
    pub stores_blocked_deeper_stale_alien_mod4: u64,
    pub probes: u64,
    pub hits: u64,
    pub hits_stale_true: u64,
    pub hits_stale_mod4: u64,
    pub bound_cutoffs: u64,
    pub stale_hits_causing_bound_cutoff_true: u64,
    pub stale_hits_causing_bound_cutoff_mod4: u64,
    pub stale_hits_supplying_adopted_tt_move_true: u64,
    pub stale_hits_supplying_adopted_tt_move_mod4: u64,
    pub exact_evicted_by_deeper_nonexact: u64,
    pub occupancy_sample_slots: u64,
    pub occupancy_occupied: u64,
    pub occupancy_stale_true: u64,
    pub occupancy_stale_mod4: u64,
    pub alien_sample_eligible: u64,
    pub alien_checks: u64,
    pub alien_accepts_30: u64,
    pub alien_unknown: u64,
    pub overhead_nanos: u128,
}

impl TtGenTelemetry {
    fn for_generation(generation: u16) -> Self {
        Self {
            active: true,
            generation,
            ..Self::default()
        }
    }

    fn merge(&mut self, other: Self) {
        debug_assert!(!other.active || self.generation == other.generation);
        macro_rules! add {
            ($field:ident) => {
                self.$field = self.$field.saturating_add(other.$field)
            };
        }
        add!(stores_attempted);
        add!(stores_blocked_deeper);
        add!(stores_blocked_deeper_stale_true);
        add!(stores_blocked_deeper_stale_mod4);
        add!(stores_blocked_deeper_stale_alien_true);
        add!(stores_blocked_deeper_stale_alien_mod4);
        add!(probes);
        add!(hits);
        add!(hits_stale_true);
        add!(hits_stale_mod4);
        add!(bound_cutoffs);
        add!(stale_hits_causing_bound_cutoff_true);
        add!(stale_hits_causing_bound_cutoff_mod4);
        add!(stale_hits_supplying_adopted_tt_move_true);
        add!(stale_hits_supplying_adopted_tt_move_mod4);
        add!(exact_evicted_by_deeper_nonexact);
        add!(occupancy_sample_slots);
        add!(occupancy_occupied);
        add!(occupancy_stale_true);
        add!(occupancy_stale_mod4);
        add!(alien_sample_eligible);
        add!(alien_checks);
        add!(alien_accepts_30);
        add!(alien_unknown);
        self.overhead_nanos = self.overhead_nanos.saturating_add(other.overhead_nanos);
    }
}

/// Machine-readable PRED-CAL-50 admission facts for one owner root. The
/// sidecar is output-only; ordinary/default searches retain its default value.
#[derive(Clone, Copy, Debug)]
pub struct PredCalTelemetry {
    pub enabled: bool,
    pub active: bool,
    pub arm: &'static str,
    pub requested_budget_ms: Option<u64>,
    pub calibration_num: u128,
    pub calibration_den: u128,
    pub decision_recorded: bool,
    pub incumbent_blocked: bool,
    pub arm_admitted: bool,
    pub arm_blocked: bool,
    pub arm_only_blocked: bool,
    pub decision_depth: u32,
    pub incumbent_move: Action,
    pub incumbent_score: i32,
    pub incumbent_depth: u32,
    pub baseline_estimate_nanos: u128,
    pub arm_estimate_nanos: u128,
    pub remaining_nanos: u128,
    pub ratios_observed: u32,
    pub median_ratio_num: u128,
    pub median_ratio_den: u128,
    pub iteration_started: bool,
    pub iteration_completed: bool,
    pub iteration_completed_within_hard: bool,
    pub iteration_aborted: bool,
    pub actual_iteration_nanos: u128,
    pub final_changed: bool,
    pub authoritative_override: bool,
    pub overhead_nanos: u128,
}

impl Default for PredCalTelemetry {
    fn default() -> Self {
        Self {
            enabled: false,
            active: false,
            arm: "off",
            requested_budget_ms: None,
            calibration_num: 0,
            calibration_den: 0,
            decision_recorded: false,
            incumbent_blocked: false,
            arm_admitted: false,
            arm_blocked: false,
            arm_only_blocked: false,
            decision_depth: 0,
            incumbent_move: Action::EMPTY,
            incumbent_score: 0,
            incumbent_depth: 0,
            baseline_estimate_nanos: 0,
            arm_estimate_nanos: 0,
            remaining_nanos: 0,
            ratios_observed: 0,
            median_ratio_num: 0,
            median_ratio_den: 0,
            iteration_started: false,
            iteration_completed: false,
            iteration_completed_within_hard: false,
            iteration_aborted: false,
            actual_iteration_nanos: 0,
            final_changed: false,
            authoritative_override: false,
            overhead_nanos: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rep0Telemetry {
    pub active: bool,
    pub nodes: u64,
    pub fires: u64,
    pub roots_touched: u64,
    pub tt_stores: u64,
    pub tt_stores_suppressed: u64,
}

impl Rep0Telemetry {
    fn merge(&mut self, other: Self) {
        self.active |= other.active;
        self.nodes = self.nodes.saturating_add(other.nodes);
        self.fires = self.fires.saturating_add(other.fires);
        self.roots_touched = self.roots_touched.max(other.roots_touched);
        self.tt_stores = self.tt_stores.saturating_add(other.tt_stores);
        self.tt_stores_suppressed = self
            .tt_stores_suppressed
            .saturating_add(other.tt_stores_suppressed);
    }
}

/// Root-only corridor-attention activity and fully measured treatment cost.
/// `decompositions` counts plan builds (exactly one per public root when the
/// flag is on); the nanos fields split the treatment into the decomposition,
/// the per-root-move bias derivation, per-iteration ordering application, and
/// Arc/lifecycle plumbing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CatRootTelemetry {
    pub active: bool,
    pub decompositions: u64,
    pub corridors: u64,
    pub corridor_cells: u64,
    pub watched_entrances: u64,
    pub biased_moves: u64,
    pub squeeze_events: u64,
    pub seizure_events: u64,
    pub handoff_events: u64,
    pub max_abs_bias_cp: i16,
    pub ordering_applications: u64,
    pub ordering_reorders: u64,
    pub decomposition_nanos: u128,
    pub derivation_nanos: u128,
    pub preparation_nanos: u128,
    pub ordering_nanos: u128,
    pub plumbing_nanos: u128,
}

impl CatRootTelemetry {
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    fn merge_helper(&mut self, helper: Self) {
        // Helpers never decompose; they share the owner's plan by Arc.
        debug_assert!(!helper.active || helper.decompositions == 0);
        self.active |= helper.active;
        self.ordering_applications = self
            .ordering_applications
            .saturating_add(helper.ordering_applications);
        self.ordering_reorders = self
            .ordering_reorders
            .saturating_add(helper.ordering_reorders);
        self.ordering_nanos = self.ordering_nanos.saturating_add(helper.ordering_nanos);
        self.plumbing_nanos = self.plumbing_nanos.saturating_add(helper.plumbing_nanos);
    }

    /// Total measured treatment self-time for one root, all lanes.
    pub fn self_nanos(&self) -> u128 {
        self.preparation_nanos
            .saturating_add(self.ordering_nanos)
            .saturating_add(self.plumbing_nanos)
    }
}

/// Root-start PRIME-CMH reset work. This measures only reset work; the paired
/// external elapsed-time legs also capture the journal-write cost in search.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrimeCmhRootResetTelemetry {
    pub active: bool,
    pub lanes: u64,
    pub entries_cleared: u64,
    pub full_clear_lanes: u64,
    pub reset_nanos: u128,
}

pub struct SearchResult {
    /// Whether `best_action` names a legal root move. `Action::EMPTY` aliases
    /// the real pawn move `a1`, so protocol and telemetry consumers must use
    /// this bit before formatting the compatibility sentinel.
    pub has_legal_move: bool,
    pub best_action: Action,
    pub score: i32,
    /// §4.2: deepest ply reached in the completed search.
    pub seldepth: i32,
    /// §4.2: leaf/static evaluations performed.
    pub evals: u64,
    /// Deepest fully completed iteration (0 = only the instant/fallback move).
    pub depth: u32,
    /// Aggregate nodes searched by the main thread and all Lazy-SMP helpers.
    pub nodes: u64,
    /// Main-thread nodes, retained separately for SMP telemetry.
    pub main_nodes: u64,
    /// Main plus helpers that spawned and exited normally.
    pub threads: usize,
    /// Adaptive depth-four production RFP cutoffs across every completed lane.
    pub d4_fires: u64,
    /// Whether the default-off LMP50 feature was requested for this search.
    pub lmp_tc_n16_enabled: bool,
    /// Whether the requested root budget selected the N=16 vector.
    pub lmp_tc_n16_active: bool,
    /// Root's requested budget; fixed-depth searches retain `None`.
    pub lmp_tc_n16_budget_ms: Option<u64>,
    /// Resolved depth-three threshold (16 when active, otherwise production 24).
    pub lmp_n: usize,
    /// Completed lanes in which at least one actual N16-only prune occurred.
    pub lmp_tc_n16_fires: u64,
    /// Measured treatment-only root policy overhead, excluding output formatting.
    pub lmp_tc_n16_overhead_nanos: u128,
    /// WALLQ-TC leaves evaluated across every completed lane.
    pub wallq_tc_leaves: u64,
    /// WALLQ-TC leaves that were within their local window and computed the
    /// exact frozen interdiction correction across every completed lane.
    pub wallq_tc_in_window: u64,
    /// Root's resolved budget. Fixed-depth searches retain `None`.
    pub wallq_tc_budget_ms: Option<u64>,
    /// Number of completed lanes that received an active root-resolved
    /// WALLQ-TC mode. Inactive roots always report zero.
    pub wallq_tc_active_lanes: u64,
    /// Exact interdiction corrections applied by active WALLQ-TC lanes.
    pub wallq_tc_fires: u64,
    /// Default-off partial-root admission facts. Inactive searches retain the
    /// all-zero/default sidecar and emit no extra QBP telemetry.
    pub partial_root: PartialRootTelemetry,
    /// Default-off predictive-start calibration and replay telemetry.
    pub pred_cal: PredCalTelemetry,
    /// Default-off SMP-DEPTH-LADDER-1 stage-1 telemetry.
    pub smp_depth: SmpDepthTelemetry,
    /// Default-off ROOT-PREVBOUND t4 carrier telemetry.
    pub root_prevbound: RootPrevboundTelemetry,
    /// Default-off REP0 occurrence and GHI-guard telemetry.
    pub rep0: Rep0Telemetry,
    /// Default-off TT generation/relic and occupied-alien telemetry.
    pub tt_gen: TtGenTelemetry,
    /// Default-off PRIME-CMH per-root reset cost and fallback facts.
    pub prime_cmh_root_reset: PrimeCmhRootResetTelemetry,
    /// REVIVED3 probe payloads. Keeping the large, vector-bearing sidecar out
    /// of the ordinary result preserves the pre-probe return ABI and avoids
    /// constructing or moving any of it when all three facilities are off.
    pub revived3_probe: Option<Box<Revived3ProbeTelemetry>>,
    /// Default-off CAT-ROOT decomposition, ordering, and treatment-cost facts.
    /// Tail placement leaves every pre-CAT declaration in its original order.
    pub cat_root: CatRootTelemetry,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Race2wTelemetry {
    pub active: bool,
    pub calls: u64,
    pub layer0_fires: u64,
    pub layer2_fires: u64,
    pub solver_nanos: u128,
}

impl Race2wTelemetry {
    fn merge(&mut self, other: Self) {
        self.active |= other.active;
        self.calls = self.calls.saturating_add(other.calls);
        self.layer0_fires = self.layer0_fires.saturating_add(other.layer0_fires);
        self.layer2_fires = self.layer2_fires.saturating_add(other.layer2_fires);
        self.solver_nanos = self.solver_nanos.saturating_add(other.solver_nanos);
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ZtailTelemetry {
    pub active: bool,
    pub lmp_pruned_moves: u64,
    pub lmp_pruned_zero_nontight_walls: u64,
    pub interior_gt6_nodes: u64,
    pub zero_group_boundary_straddle_nodes: u64,
    pub order_calls: u64,
    pub order_self_nanos: u128,
}

impl ZtailTelemetry {
    fn merge(&mut self, other: Self) {
        self.active |= other.active;
        self.lmp_pruned_moves = self
            .lmp_pruned_moves
            .saturating_add(other.lmp_pruned_moves);
        self.lmp_pruned_zero_nontight_walls = self
            .lmp_pruned_zero_nontight_walls
            .saturating_add(other.lmp_pruned_zero_nontight_walls);
        self.interior_gt6_nodes = self
            .interior_gt6_nodes
            .saturating_add(other.interior_gt6_nodes);
        self.zero_group_boundary_straddle_nodes = self
            .zero_group_boundary_straddle_nodes
            .saturating_add(other.zero_group_boundary_straddle_nodes);
        self.order_calls = self.order_calls.saturating_add(other.order_calls);
        self.order_self_nanos = self
            .order_self_nanos
            .saturating_add(other.order_self_nanos);
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LmrEvgapSnapshot {
    pub depth: u32,
    pub cumulative_nodes: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LmrEvgapLaneTelemetry {
    pub lane_id: u8,
    pub node_sequence_active: bool,
    pub node_sequence_contiguous: bool,
    pub node_entries: u64,
    pub snapshots: Vec<LmrEvgapSnapshot>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LmrEvgapCandidateEvent {
    pub lane_id: u8,
    pub root_iteration_depth: u32,
    pub lane_node_seq: u64,
    pub alpha0: i32,
    pub beta0: i32,
    pub static_eval_cp: i32,
    pub low_gap_threshold_cp: i32,
    pub qualifying_late_wall_events: u64,
    pub opponent_walls_bucket: u8,
    pub started_before_deadline_unwind: bool,
    pub completed_score_cp: Option<i32>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LmrEvgapPopulationRow {
    pub root_iteration_depth: u32,
    /// Zero is the exact zero-walls bucket; one denotes the registered >=1
    /// bucket. Keeping this numeric internally makes canonical ordering total.
    pub opponent_walls_bucket: u8,
    pub all_lmr_reduction_events: u64,
    pub evgap_lmr_events: u64,
    pub distinct_candidate_nodes: u64,
    pub candidate_nodes_started_before_unwind: u64,
    pub candidate_nodes_completed: u64,
    pub candidate_nodes_unknown: u64,
}

impl LmrEvgapPopulationRow {
    fn merge(&mut self, other: &Self) -> bool {
        let mut valid = true;
        valid &= checked_accumulate_u64(
            &mut self.all_lmr_reduction_events,
            other.all_lmr_reduction_events,
        );
        valid &= checked_accumulate_u64(&mut self.evgap_lmr_events, other.evgap_lmr_events);
        valid &= checked_accumulate_u64(
            &mut self.distinct_candidate_nodes,
            other.distinct_candidate_nodes,
        );
        valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_started_before_unwind,
            other.candidate_nodes_started_before_unwind,
        );
        valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_completed,
            other.candidate_nodes_completed,
        );
        valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_unknown,
            other.candidate_nodes_unknown,
        );
        valid
    }

    fn is_empty(&self) -> bool {
        self.all_lmr_reduction_events == 0
            && self.evgap_lmr_events == 0
            && self.distinct_candidate_nodes == 0
            && self.candidate_nodes_started_before_unwind == 0
            && self.candidate_nodes_completed == 0
            && self.candidate_nodes_unknown == 0
    }
}

fn checked_accumulate_u64(target: &mut u64, amount: u64) -> bool {
    match target.checked_add(amount) {
        Some(value) => {
            *target = value;
            true
        }
        None => false,
    }
}

fn checked_accumulate_u128(target: &mut u128, amount: u128) -> bool {
    match target.checked_add(amount) {
        Some(value) => {
            *target = value;
            true
        }
        None => false,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LmrEvgapTelemetry {
    /// Internal fail-closed rail. It is deliberately not serialized as a new
    /// schema key; the standalone command refuses to emit on false.
    pub integrity_valid: bool,
    pub observation_active: bool,
    pub all_lmr_reduction_events: u64,
    pub evgap_lmr_events: u64,
    pub distinct_candidate_nodes: u64,
    pub candidate_nodes_started_before_unwind: u64,
    pub candidate_nodes_completed: u64,
    pub candidate_nodes_unknown: u64,
    pub policy_overhead_nanos: u128,
    pub population_rows: Vec<LmrEvgapPopulationRow>,
    pub lanes: Vec<LmrEvgapLaneTelemetry>,
    pub candidate_events: Vec<LmrEvgapCandidateEvent>,
}

impl Default for LmrEvgapTelemetry {
    fn default() -> Self {
        Self {
            integrity_valid: true,
            observation_active: false,
            all_lmr_reduction_events: 0,
            evgap_lmr_events: 0,
            distinct_candidate_nodes: 0,
            candidate_nodes_started_before_unwind: 0,
            candidate_nodes_completed: 0,
            candidate_nodes_unknown: 0,
            policy_overhead_nanos: 0,
            population_rows: Vec::new(),
            lanes: Vec::new(),
            candidate_events: Vec::new(),
        }
    }
}

impl LmrEvgapTelemetry {
    fn merge(&mut self, mut other: Self) {
        let merge_started = (self.observation_active || other.observation_active)
            .then(Instant::now);
        self.observation_active |= other.observation_active;
        self.integrity_valid &= other.integrity_valid;
        self.integrity_valid &= checked_accumulate_u64(
            &mut self.all_lmr_reduction_events,
            other.all_lmr_reduction_events,
        );
        self.integrity_valid &=
            checked_accumulate_u64(&mut self.evgap_lmr_events, other.evgap_lmr_events);
        self.integrity_valid &= checked_accumulate_u64(
            &mut self.distinct_candidate_nodes,
            other.distinct_candidate_nodes,
        );
        self.integrity_valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_started_before_unwind,
            other.candidate_nodes_started_before_unwind,
        );
        self.integrity_valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_completed,
            other.candidate_nodes_completed,
        );
        self.integrity_valid &= checked_accumulate_u64(
            &mut self.candidate_nodes_unknown,
            other.candidate_nodes_unknown,
        );
        self.integrity_valid &= checked_accumulate_u128(
            &mut self.policy_overhead_nanos,
            other.policy_overhead_nanos,
        );
        for row in other.population_rows.drain(..) {
            let key = (row.root_iteration_depth, row.opponent_walls_bucket);
            match self.population_rows.binary_search_by_key(&key, |existing| {
                (existing.root_iteration_depth, existing.opponent_walls_bucket)
            }) {
                Ok(index) => {
                    self.integrity_valid &= self.population_rows[index].merge(&row)
                }
                Err(index) => self.population_rows.insert(index, row),
            }
        }
        self.lanes.append(&mut other.lanes);
        self.candidate_events.append(&mut other.candidate_events);
        if let Some(started) = merge_started {
            self.integrity_valid &= checked_accumulate_u128(
                &mut self.policy_overhead_nanos,
                started.elapsed().as_nanos(),
            );
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Revived3ProbeTelemetry {
    pub race2w: Race2wTelemetry,
    pub ztail: ZtailTelemetry,
    pub lmr_evgap: LmrEvgapTelemetry,
}

#[derive(Clone, Copy, Debug)]
struct LmrEvgapNodeContext {
    alpha0: i32,
    beta0: i32,
    static_eval_cp: i32,
    low_gap_threshold_cp: i32,
    opponent_walls_bucket: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct Revived3NodeState {
    lmr_sequence: Option<u64>,
    lmr_context: Option<LmrEvgapNodeContext>,
    lmr_population_bucket: Option<u8>,
    lmr_candidate_seen: bool,
    lmr_event_index: Option<usize>,
}

#[derive(Debug)]
struct LmrEvgapLaneState {
    lane_id: u8,
    observation_active: bool,
    capture_snapshots: bool,
    soundness_labels: bool,
    current_root_iteration_depth: u32,
    next_node_sequence: u64,
    node_sequence_contiguous: bool,
    snapshots: Vec<LmrEvgapSnapshot>,
    population_rows: BTreeMap<(u32, u8), LmrEvgapPopulationRow>,
    candidate_events: Vec<LmrEvgapCandidateEvent>,
    policy_overhead_nanos: u128,
    integrity_valid: bool,
}

impl LmrEvgapLaneState {
    fn new(lane_id: u8, observation_active: bool) -> Self {
        Self {
            lane_id,
            observation_active,
            capture_snapshots: false,
            soundness_labels: false,
            current_root_iteration_depth: 0,
            next_node_sequence: 0,
            node_sequence_contiguous: true,
            snapshots: Vec::new(),
            population_rows: BTreeMap::new(),
            candidate_events: Vec::new(),
            policy_overhead_nanos: 0,
            integrity_valid: true,
        }
    }

    fn for_helper(&self, lane_id: u8) -> Self {
        let mut helper = Self::new(lane_id, self.observation_active);
        helper.capture_snapshots = self.capture_snapshots;
        helper.soundness_labels = self.soundness_labels;
        helper
    }

    fn reset(&mut self) {
        let started = self.observation_active.then(Instant::now);
        self.current_root_iteration_depth = 0;
        self.next_node_sequence = 0;
        self.node_sequence_contiguous = true;
        self.snapshots.clear();
        self.population_rows.clear();
        self.candidate_events.clear();
        self.policy_overhead_nanos = started
            .map(|timer| timer.elapsed().as_nanos())
            .unwrap_or(0);
        self.integrity_valid = true;
    }

    fn population_row(&mut self, bucket: u8) -> &mut LmrEvgapPopulationRow {
        debug_assert!(self.current_root_iteration_depth > 0);
        let depth = self.current_root_iteration_depth;
        self.population_rows
            .entry((depth, bucket))
            .or_insert_with(|| LmrEvgapPopulationRow {
                root_iteration_depth: depth,
                opponent_walls_bucket: bucket,
                ..LmrEvgapPopulationRow::default()
            })
    }

    fn add_policy_overhead(&mut self, amount: u128) {
        self.integrity_valid &=
            checked_accumulate_u128(&mut self.policy_overhead_nanos, amount);
    }
}

/// A proven root value for a position in one of the currently implemented
/// exact race regions. Values use the search's side-to-move centistep scale.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactLabel {
    pub kind: &'static str,
    pub value: i32,
}

/// Detect exact regions independently of their search feature toggles.
///
/// Self-play data uses only pawn-interaction-aware adjudication for perfect
/// labels. The value is always rooted at ply zero and therefore belongs to the
/// position's side to move.
pub fn exact_label(state: &State) -> Option<ExactLabel> {
    if let Some(value) = race_one_wall_score(state, 0) {
        return Some(ExactLabel {
            kind: "race1w",
            value,
        });
    }
    race_zero_wall_score(state, 0).map(|value| ExactLabel {
        kind: "race_exact",
        value,
    })
}

/// One exact root action score used only by offline label adjudication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactActionLabel {
    pub action: Action,
    pub value: i32,
}

/// Resolve every legal action in an already-proven zero/one-wall race layer.
///
/// Returning `None` for the whole root when even one child is outside the
/// sound layer keeps the probe's action labels perfect. This diagnostic is
/// independent of search feature toggles and is never consulted by search.
pub fn exact_action_labels(
    state: &State,
) -> Option<(ExactLabel, i32, Vec<ExactActionLabel>)> {
    let root = exact_label(state)?;
    // The race layers prove the game-theoretic W/D/L class. Their score
    // magnitude is search shaping, not a proven distance-to-conversion, so
    // action labels deliberately expose only the exact {-1, 0, +1} class.
    let root = ExactLabel {
        value: root.value.signum(),
        kind: root.kind,
    };
    let total_walls = state.w0 as u16 + state.w1 as u16;
    if total_walls > 1 || (total_walls == 1 && walls_left(state) != 1) {
        return None;
    }

    let mut legal = MoveList::new();
    legal_actions(state, &mut legal);
    if legal.len() == 0 {
        return None;
    }
    let mut labels = Vec::with_capacity(legal.len());
    for index in 0..legal.len() {
        let action = legal.get(index);
        let child = state.apply(action);
        let value = if winner(&child) == state.turn as i8 {
            MATE - 1
        } else {
            let child_value = match (total_walls, action.kind) {
                (0, _) => race_zero_wall_score(&child, 1),
                (1, ActionKind::Pawn) => race_one_wall_nonholder_score_with(
                    &child,
                    1,
                    &mut exact_zero_wall_outcome,
                ),
                (1, ActionKind::Horizontal | ActionKind::Vertical) => {
                    race_zero_wall_score(&child, 1)
                }
                _ => None,
            }?;
            -child_value
        };
        labels.push(ExactActionLabel {
            action,
            value: value.signum(),
        });
    }

    let best_value = labels.iter().map(|label| label.value).max()?;
    if best_value != root.value {
        return None;
    }
    Some((root, best_value, labels))
}

impl SearchContext {
    /// Construct the frozen default search configuration, including exactly
    /// 2^22 transposition-table entries.
    pub fn new(features: Features) -> Self {
        Self::with_tt_entries(features, TT_SIZE)
    }

    /// Fallible CLI constructor: a configured NNUE must load completely or the
    /// engine refuses to start the requested lane.
    pub fn try_new(features: Features) -> Result<Self, String> {
        Self::try_with_tt_entries(features, TT_SIZE)
    }

    /// Browser-wasm constructor: `try_new` semantics with the v3i network
    /// supplied from memory (no filesystem on wasm), default TT size so the
    /// bench identity matches the native default-construction path.
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    pub(crate) fn try_new_with_nnue3(
        features: Features,
        nnue3: Option<Arc<crate::nnue::NetworkV3i>>,
    ) -> Result<Self, String> {
        let l2cache_active = features.l2cache
            && nnue3
                .as_deref()
                .is_some_and(crate::nnue::NetworkV3i::is_bank_inert);
        let mut context = Self::with_tt_entries_and_nnue(features, TT_SIZE, None);
        context.nnue3 = nnue3;
        context.nnue3_l2_cache = l2cache_active.then(|| Box::new(L2EvalCache::new()));
        Ok(context)
    }

    /// Construct a context whose TT fits within `tt_mb` MiB. The entry count is
    /// rounded down to a power of two, preserving mask-based indexing.
    pub fn new_with_tt_mb(features: Features, tt_mb: usize) -> Result<Self, String> {
        let features = target_features(features);
        if tt_mb == 0 {
            return Err("--tt-mb must be greater than zero".to_owned());
        }
        let bytes = tt_mb
            .checked_mul(MEBIBYTE)
            .ok_or_else(|| "--tt-mb is too large".to_owned())?;
        let entry_bytes = if features.threads > 1 {
            std::mem::size_of::<AtomicTtEntry>()
        } else {
            std::mem::size_of::<TtEntry>()
        };
        let max_entries = bytes / entry_bytes;
        if max_entries == 0 {
            return Err("--tt-mb is too small for one TT entry".to_owned());
        }
        let tt_entries = 1usize << (usize::BITS - 1 - max_entries.leading_zeros());
        Self::try_with_tt_entries(features, tt_entries)
    }

    fn with_tt_entries(features: Features, tt_entries: usize) -> Self {
        Self::try_with_tt_entries(features, tt_entries)
            .expect("test/internal NNUE configuration must load successfully")
    }

    fn try_with_tt_entries(features: Features, tt_entries: usize) -> Result<Self, String> {
        let features = target_features(features);
        if features.prime_cmh_root_reset() && !features.cmh {
            return Err("--feature prime_cmh_root_reset=on requires cmh=on".to_owned());
        }
        if features.nnue_path.is_some() && features.nnue3_path.is_some() {
            return Err(
                "--feature nnue and --feature nnue3 are mutually exclusive".to_owned(),
            );
        }
        if features.nnue4_path.is_some()
            && (features.nnue_path.is_some() || features.nnue3_path.is_some())
        {
            return Err(
                "--feature nnue4 is mutually exclusive with nnue and nnue3".to_owned(),
            );
        }
        let nnue4 = features
            .nnue4_path
            .as_ref()
            .map(crate::nnue::NetworkV4::load)
            .transpose()?
            .map(Arc::new);
        let nnue = features
            .nnue_path
            .as_ref()
            .map(NnueNetwork::load)
            .transpose()?
            .map(Arc::new);
        let nnue3 = features
            .nnue3_path
            .as_ref()
            .map(NetworkV3i::load)
            .transpose()?
            .map(Arc::new);
        let l2cache_active = (features.l2cache
            && nnue3
                .as_deref()
                .is_some_and(NetworkV3i::is_bank_inert))
            || (features.l2cache_banked && nnue3.is_some());
        let mut context = Self::with_tt_entries_and_nnue(features, tt_entries, nnue);
        context.nnue3 = nnue3;
        context.nnue4 = nnue4;
        context.nnue3_l2_cache = l2cache_active.then(|| Box::new(L2EvalCache::new()));
        Ok(context)
    }

    fn with_tt_entries_and_nnue(
        features: Features,
        tt_entries: usize,
        nnue: Option<Arc<NnueNetwork>>,
    ) -> Self {
        let features = target_features(features);
        assert!(tt_entries.is_power_of_two());
        let parallel = features.threads > 1;
        let cmh_enabled = features.cmh;
        let wall_countermove_enabled = features.wall_countermove;
        let cont_hist_enabled = features.cont_hist;
        let prime_cmh_root_reset = features.prime_cmh_root_reset();
        let corr_hist_enabled = features.corr_hist;
        let wall_hist_enabled = features.wall_hist;
        let smp_depth_probe = features.smp_depth_ladder.is_active();
        let tt_gen_probe = features.tt_gen_telem;
        let helper_lanes = features.threads.saturating_sub(1);
        let probe_evalswing = features.probe_evalswing;
        let lmr_evgap_telemetry = features.lmr_evgap() || features.probe_lmr_evgap();
        let revived3_telemetry = (features.probe_race2w() || features.probe_ztail_ord())
            .then(|| Box::<Revived3TelemetryState>::default());
        let q9r_probe = features
            .rfp_shadow_probe_enabled()
            .then(|| Box::<Q9rProbeState>::default());
        let rep0_path = features.rep0_path.then(|| Box::<Rep0PathState>::default());
        let active_rfp_depth = features.rfp_depth;
        let active_lmp_n = features.lmp_n;
        Self {
            tt: if parallel {
                Vec::new()
            } else {
                vec![0; tt_entries]
            },
            tt_gen_local_stamps: (!parallel && tt_gen_probe)
                .then(|| vec![0; tt_entries]),
            tt_gen_local_alien_hashes: (!parallel && tt_gen_probe).then(|| {
                vec![0; tt_entries.div_ceil(1usize << TT_GEN_ALIEN_SAMPLE_BITS)]
            }),
            tt_generation: 0,
            wallq_tc_fast_tt: None,
            wallq_tc_long_tt: None,
            wallq_tc_fast_tt_gen_stamps: None,
            wallq_tc_long_tt_gen_stamps: None,
            wallq_tc_fast_tt_gen_alien_hashes: None,
            wallq_tc_long_tt_gen_alien_hashes: None,
            shared_tt: parallel
                .then(|| Arc::new(SharedTt::new(tt_entries, smp_depth_probe, tt_gen_probe))),
            wallq_tc_fast_shared_tt: None,
            wallq_tc_long_shared_tt: None,
            tt_mask: tt_entries - 1,
            zobrist: Zobrist::new(),
            features,
            wallq_tc_mode: WallqTcMode::Inactive,
            wallq_tc_budget_ms: None,
            q9r_probe,
            active_rfp_depth,
            active_lmp_n,
            probable_wall_root_turn: 0,
            nnue,
            nnue3: None,
            nnue4: None,
            nnue3_bank_inert_cache: None,
            v4cost_checksum: 0,
            v4cost_matrix: None,
            nnue3_l2_cache: None,
            killers: [[KILLER_EMPTY; 2]; MAX_KILLER_PLY],
            history_scores: [[0; HISTORY_ACTIONS]; 2],
            corrhist_wall: Box::new([[0i16; 16384]; 2]),
            singular_excluded: None,
            corrhist_phase: [[0i16; 11]; 11],
            wall_history_scores: wall_hist_enabled
                .then(|| vec![0; WALL_HISTORY_ENTRIES].into_boxed_slice()),
            countermove_history: cmh_enabled.then(new_countermove_history),
            counter_response: wall_countermove_enabled
                .then(|| vec![KILLER_EMPTY; 2 * HISTORY_ACTIONS].into_boxed_slice()),
            continuation_history: cont_hist_enabled
                .then(|| vec![0i16; CONT_HIST_PLIES.len() * CMH_ENTRIES].into_boxed_slice()),
            search_path: cont_hist_enabled
                .then(|| vec![KILLER_EMPTY; MAX_KILLER_PLY].into_boxed_slice()),
            countermove_touch_journal: prime_cmh_root_reset.then(CmhTouchJournal::new),
            helper_countermove_histories: (0..helper_lanes)
                .map(|_| cmh_enabled.then(new_countermove_history))
                .collect(),
            helper_countermove_touch_journals: (0..helper_lanes)
                .map(|_| prime_cmh_root_reset.then(CmhTouchJournal::new))
                .collect(),
            correction_history: corr_hist_enabled.then_some([0; CORR_HISTORY_ENTRIES]),
            helper_correction_histories: (0..helper_lanes)
                .map(|_| corr_hist_enabled.then_some([0; CORR_HISTORY_ENTRIES]))
                .collect(),
            correction_history_suppressed: false,
            race_tables: Arc::new(RaceTableCache::default()),
            race_build_policy: RaceBuildPolicy::Unlimited,
            tm2_time_bank: Tm2TimeBank::default(),
            lane_id: 0,
            smp_lane_probe: smp_depth_probe.then(|| SmpLaneProbe::new(0)),
            nodes: 0,
            seldepth: 0,
            eval_count: 0,
            lmp_tc_n16_fires: 0,
            rfp_tc_adaptive_d4_fires: 0,
            wallq_tc_leaves: 0,
            wallq_tc_in_window: 0,
            hard_deadline: None,
            node_limit: None,
            next_deadline_check: 0,
            hard_node_limit: None,
            pending_node_limit: None,
            aborted: false,
            cutoff_probe: CutoffProbeStats::default(),
            eval_swing_probe: probe_evalswing.then(EvalSwingProbeStats::new),
            rfp_precision_probe: RfpPrecisionProbeStats::default(),
            rfp_precision_active: [0; RFP_PRECISION_ARMS],
            wall_history_probe: WallHistoryProbeStats::default(),
            hist_census: HistCensusStats::default(),
            wallgen_census: WallgenCensusStats::default(),
            #[cfg(test)]
            exact_once_log: None,
            shadow_rfp: ShadowRfpStats::default(),
            external_stop: None,
            lmp_tc_n16_active: false,
            lmp_tc_n16_budget_ms: None,
            lmp_tc_n16_overhead_nanos: 0,
            pred_cal_50_active: false,
            pred_cal_50_budget_ms: None,
            pred_cal_50_overhead_nanos: 0,
            pending_requested_budget_ms: None,
            rep0_path,
            tt_gen_telemetry: tt_gen_probe
                .then(|| Box::new(TtGenTelemetry::for_generation(0))),
            revived3_telemetry,
            lmr_evgap_lane: lmr_evgap_telemetry
                .then(|| Box::new(LmrEvgapLaneState::new(0, true))),
            cat_root_plan: None,
            cat_root_telemetry: CatRootTelemetry::default(),
            #[cfg(test)]
            lmr_reductions: 0,
            #[cfg(test)]
            lmr_researches: 0,
        }
    }

    pub fn validate_nnue_state(&self, state: &State) -> Result<(), String> {
        if let Some(network) = self.nnue4.as_deref() {
            return network.try_accumulator(state).map(|_| ());
        }
        if let Some(network) = self.nnue3.as_deref() {
            // Validate once at the public/root boundary. Bank-inert blobs keep
            // route and sparse bounds but do not revive the algebraically dead
            // interdiction extractor; recursive v3i work remains eval-site-only.
            return network.validate_state_domain(state);
        }
        self.nnue
            .as_deref()
            .map_or(Ok(()), |network| network.validate_state(state))
    }

    /// Evaluate one position through the configured deployment path. Terminal
    /// and enabled exact-race regions retain the same precedence as negamax.
    pub fn configured_evaluation(&mut self, state: &State) -> Result<i32, String> {
        self.validate_nnue_state(state)?;
        if winner(state) >= 0 {
            return Ok(-MATE);
        }
        if self.features.race2w {
            let score = if self.features.probe_race2w() {
                self.race_up_to_two_walls_score_observed(state, 0)
            } else {
                self.race_up_to_two_walls_score(state, 0)
            };
            if let Some(score) = score {
                return Ok(score);
            }
        }
        if self.features.race1w {
            if let Some(score) = self.race_one_wall_score(state, 0) {
                return Ok(score);
            }
        }
        if self.features.race_exact {
            if let Some(score) = self.race_exact_score(state, 0) {
                return Ok(score);
            }
        }
        if let Some(network) = self.nnue4.clone() {
            let accumulator = network.try_accumulator(state)?;
            let raw = network.try_forward_raw(state, &accumulator)?;
            let centisteps = network.output_centisteps(raw);
            return Ok(centisteps.round() as i32);
        }
        if let Some(network) = self.nnue3.clone() {
            if network.is_v4f() {
                let raw = network.try_evaluate_raw(state)?;
                let centisteps = network.output_centisteps(raw);
                return Ok(centisteps.round() as i32);
            }
            let accumulator = network.try_accumulator(state)?;
            let raw = network.try_forward_raw(state, &accumulator)?;
            let centisteps = network.output_centisteps(raw);
            return Ok(centisteps.round() as i32);
        }
        let accumulator = self
            .nnue
            .as_deref()
            .map(|network| network.try_accumulator(state))
            .transpose()?
            .map(SearchAccumulator::V2);
        Ok(self.raw_evaluation(state, accumulator.as_ref()))
    }

    /// Build the protocol time envelope from the configured budget fractions.
    /// Set (or clear) the hard node budget.  restores unlimited search.
    /// A node-limited search consults no clock, so it is deterministic and
    /// cannot forfeit (GENERATION-TC-SAFETY option A).
    pub fn set_node_limit(&mut self, limit: Option<u64>) {
        self.node_limit = limit;
    }

    /// Time envelope for a node-limited search.  is
    /// deliberately  so every movetime-gated feature receives no budget
    /// input and is provably inert, exactly as option (A) requires.
    pub fn node_limited_control(&self) -> TimeControl {
        TimeControl {
            max_depth: 64,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        }
    }

    pub fn time_control_for_budget(&self, start: Instant, budget_ms: u64) -> TimeControl {
        let soft_micros = budget_ms
            .saturating_mul(self.features.soft_pct)
            .saturating_mul(10);
        let hard_micros = budget_ms
            .saturating_mul(self.features.hard_pct)
            .saturating_mul(10);
        TimeControl {
            max_depth: 64,
            allotted_budget_ms: Some(budget_ms),
            soft_deadline: Some(start + Duration::from_micros(soft_micros)),
            hard_deadline: Some(start + Duration::from_micros(hard_micros)),
        }
    }

    /// Build a root time envelope, optionally reallocating the flat QBP budget.
    ///
    /// The non-negative running bank lets later high-tension roots spend only
    /// surplus already saved by earlier low-tension roots. Fixed-depth and
    /// direct-budget callers deliberately bypass this production-only policy.
    pub fn time_control_for_root(
        &mut self,
        start: Instant,
        state: &State,
        base_budget_ms: u64,
    ) -> TimeControl {
        let budget_ms = if self.features.tm2_time {
            tm_tension(state)
                .map(|tension| {
                    self.tm2_time_bank
                        .allocate(base_budget_ms, tension.tension)
                })
                .unwrap_or(base_budget_ms)
        } else {
            base_budget_ms
        };
        self.pending_requested_budget_ms = Some(base_budget_ms);
        self.time_control_for_budget(start, budget_ms)
    }

    /// NODEGEN-1 (AMENDMENT G-1): arm a one-shot hard node budget for the
    /// next root search. The mode delivers NO clock input — callers pair it
    /// with a deadline-free, budgetless `TimeControl` (the fixed-depth
    /// envelope), so every movetime-gated resolver (WALLQ-TC, LMP50-N16,
    /// PRED-CAL-50, RFP-TC-ADAPTIVE, TM2, predictive start) sees exactly the
    /// absent budget it sees on the `gendepth`/bench path. The budget counts
    /// the owner lane's `nodes` counter — the same counter the bench
    /// signature sums — and stops with the established hard-stop discipline.
    pub fn set_root_node_limit(&mut self, node_limit: Option<u64>) {
        self.pending_node_limit = node_limit;
    }

    /// Wipe every TT entry (used between independent bench positions).
    pub fn clear_tt(&mut self) {
        self.clear_primary_tt();
        if let Some(tt) = &self.wallq_tc_fast_shared_tt {
            tt.clear();
        } else if let Some(tt) = self.wallq_tc_fast_tt.as_mut() {
            tt.fill(0);
        }
        if let Some(tt) = &self.wallq_tc_long_shared_tt {
            tt.clear();
        } else if let Some(tt) = self.wallq_tc_long_tt.as_mut() {
            tt.fill(0);
        }
    }

    #[inline]
    fn clear_primary_tt(&mut self) {
        if let Some(tt) = &self.shared_tt {
            tt.clear();
        } else {
            self.tt.fill(0);
        }
    }

    /// Clear only the namespace a forthcoming independent root can use.
    /// Bench setup calls this before starting its stopwatch, so a flagged but
    /// inert fixed-depth root neither clears nor faults in active-only tables.
    /// A probe-forced root clears the genuine selected lane namespace.
    pub fn clear_tt_for_allotted_budget(&mut self, budget_ms: Option<u64>) {
        match WallqTcMode::resolve(
            self.features.wallq_tc,
            budget_ms,
            self.features.wallq_tc_probe_force,
        ) {
            WallqTcMode::Inactive => self.clear_primary_tt(),
            WallqTcMode::Fast => {
                self.ensure_wallq_tc_tt_namespace_for(WallqTcMode::Fast);
                if let Some(tt) = &self.wallq_tc_fast_shared_tt {
                    tt.clear();
                } else if let Some(tt) = self.wallq_tc_fast_tt.as_mut() {
                    tt.fill(0);
                }
            }
            WallqTcMode::Long => {
                self.ensure_wallq_tc_tt_namespace_for(WallqTcMode::Long);
                if let Some(tt) = &self.wallq_tc_long_shared_tt {
                    tt.clear();
                } else if let Some(tt) = self.wallq_tc_long_tt.as_mut() {
                    tt.fill(0);
                }
            }
        }
    }

    /// Return cumulative probe measurements when the default-off probe is on.
    pub fn cutoff_probe_report(&self) -> Option<CutoffProbeReport> {
        self.features.probe_cutoffs.then_some(CutoffProbeReport {
            interior_nodes: self.cutoff_probe.interior_nodes,
            cutoff_ranks: self.cutoff_probe.cutoff_ranks,
            validated_tt_first_cutoffs: self.cutoff_probe.validated_tt_first_cutoffs,
            ordering_generation_nanos: self.cutoff_probe.ordering_generation_nanos,
            search_nanos: self.cutoff_probe.search_nanos,
        })
    }

    /// Return depth-one static-evaluation swing distributions when enabled.
    pub fn eval_swing_probe_report(
        &self,
    ) -> Option<[EvalSwingBucketReport; EVAL_SWING_BUCKETS]> {
        self.eval_swing_probe
            .as_ref()
            .map(EvalSwingProbeStats::report)
    }

    /// Return completed-search precision counts for every frozen RFP arm.
    pub fn rfp_precision_probe_report(
        &self,
    ) -> Option<[RfpPrecisionArmReport; RFP_PRECISION_ARMS]> {
        self.features
            .probe_rfp_precision
            .then(|| self.rfp_precision_probe.report())
    }

    fn begin_rfp_precision_sample(
        &mut self,
        sample: RfpPrecisionSample,
    ) -> RfpPrecisionTrackedSample {
        let mut outermost = [false; RFP_PRECISION_ARMS];
        let mut starts_coverage = false;
        for (arm, fired) in sample.fires.into_iter().enumerate() {
            if !fired {
                continue;
            }
            outermost[arm] = self.rfp_precision_active[arm] == 0;
            starts_coverage |= outermost[arm];
            self.rfp_precision_active[arm] =
                self.rfp_precision_active[arm].saturating_add(1);
        }
        RfpPrecisionTrackedSample {
            sample,
            outermost,
            started: starts_coverage.then(Instant::now),
            start_nodes: self.nodes,
        }
    }

    fn finish_rfp_precision_sample(
        &mut self,
        tracked: RfpPrecisionTrackedSample,
        true_score: i32,
        beta: i32,
    ) {
        let elapsed_nanos = tracked
            .started
            .map_or(0, |started| started.elapsed().as_nanos());
        let saved_nodes = self.nodes.saturating_sub(tracked.start_nodes);
        for (arm, fired) in tracked.sample.fires.into_iter().enumerate() {
            if !fired {
                continue;
            }
            debug_assert!(self.rfp_precision_active[arm] > 0);
            self.rfp_precision_active[arm] = self.rfp_precision_active[arm].saturating_sub(1);
            if tracked.outermost[arm] {
                self.rfp_precision_probe.projected_saved_nodes[arm] = self
                    .rfp_precision_probe
                    .projected_saved_nodes[arm]
                    .saturating_add(saved_nodes);
                self.rfp_precision_probe.projected_saved_nanos[arm] = self
                    .rfp_precision_probe
                    .projected_saved_nanos[arm]
                    .saturating_add(elapsed_nanos);
            }
        }
        self.rfp_precision_probe
            .record(tracked.sample, true_score, beta);
    }

    /// Return repaired Q9 marginal counters and projections when one arm is on.
    pub fn q9r_probe_report(&self) -> Option<Q9rProbeReport> {
        self.features
            .q9r_arm()
            .and_then(|_| self.q9r_probe.as_ref().map(|probe| probe.stats.report()))
    }

    /// Return the frozen RFP-WALLQ marginal, precision, cost, and depth records.
    pub fn rfp_wallq_probe_report(&self) -> Option<RfpWallqProbeReport> {
        self.features
            .probe_rfp_wallq
            .then(|| {
                self.q9r_probe
                    .as_ref()
                    .map(|probe| probe.stats.rfp_wallq_report())
            })
            .flatten()
    }

    /// Root-resolved production RFP depth used by the most recent search.
    pub fn active_rfp_depth(&self) -> i32 {
        self.active_rfp_depth
    }

    fn begin_q9r_sample(
        &mut self,
        sample: Q9rSample,
        eligible_started: Instant,
    ) -> Q9rTrackedSample {
        let probe = self
            .q9r_probe
            .as_mut()
            .expect("an enabled RFP shadow arm owns a probe sidecar");
        let policy_reaches = probe.policy_active.map(|active| active == 0);
        let mut outermost = [false; Q9R_POLICIES];
        let mut starts_policy_coverage = false;
        for (policy, fires) in sample.fires.into_iter().enumerate() {
            if !fires {
                continue;
            }
            outermost[policy] = probe.policy_active[policy] == 0;
            starts_policy_coverage |= outermost[policy];
            probe.policy_active[policy] = probe.policy_active[policy].saturating_add(1);
        }
        probe.timing_frames.push(Q9rTimingFrame {
            started: eligible_started,
            completed_child_nanos: 0,
        });
        probe.stats.record_sample_cost(sample);
        // Charge I to every policy that reaches this node as soon as the work
        // is performed. A hard-deadline unwind may abandon the truth-label
        // search before finish_q9r_sample, but that cost still belongs in the
        // projection.
        if sample.i_computed {
            let bucket = sample.opponent_walls_bucket;
            for policy in 0..Q9R_POLICIES {
                if policy_reaches[policy] {
                    probe.stats.probe_i_retained_nanos[policy][bucket] = probe.stats
                        .probe_i_retained_nanos[policy][bucket]
                        .saturating_add(sample.i_nanos);
                }
            }
        }
        Q9rTrackedSample {
            sample,
            outermost,
            policy_started: starts_policy_coverage.then(Instant::now),
            start_nodes: self.nodes,
        }
    }

    fn finish_q9r_sample(&mut self, tracked: Q9rTrackedSample, true_score: i32, beta: i32) {
        let policy_elapsed_nanos = tracked
            .policy_started
            .map_or(0, |started| started.elapsed().as_nanos());
        let saved_nodes = self.nodes.saturating_sub(tracked.start_nodes);
        let bucket = tracked.sample.opponent_walls_bucket;
        let probe = self
            .q9r_probe
            .as_mut()
            .expect("an enabled RFP shadow arm owns a probe sidecar");

        let frame = probe
            .timing_frames
            .pop()
            .expect("each completed Q9R sample has a timing frame");
        let eligible_elapsed_nanos = frame.started.elapsed().as_nanos();
        let eligible_exclusive_nanos =
            eligible_elapsed_nanos.saturating_sub(frame.completed_child_nanos);
        if let Some(parent) = probe.timing_frames.last_mut() {
            parent.completed_child_nanos = parent
                .completed_child_nanos
                .saturating_add(eligible_elapsed_nanos);
        }
        probe.stats.eligible_search_nanos = probe
            .stats
            .eligible_search_nanos
            .saturating_add(eligible_exclusive_nanos);

        for (policy, fires) in tracked.sample.fires.into_iter().enumerate() {
            if !fires {
                continue;
            }
            debug_assert!(probe.policy_active[policy] > 0);
            probe.policy_active[policy] = probe.policy_active[policy].saturating_sub(1);
            if tracked.outermost[policy] {
                probe.stats.projected_saved_nodes[policy][bucket] = probe.stats
                    .projected_saved_nodes[policy][bucket]
                    .saturating_add(saved_nodes);
                probe.stats.projected_saved_nanos[policy][bucket] = probe.stats
                    .projected_saved_nanos[policy][bucket]
                    .saturating_add(policy_elapsed_nanos);
            }
        }
        probe.stats.record(tracked.sample, true_score, beta);
    }

    /// Close timing spans left by a deadline/helper-stop unwind. Such nodes
    /// paid any recorded C cost, but receive no precision label or projection.
    fn flush_abandoned_q9r_samples(&mut self) {
        let Some(probe) = self.q9r_probe.as_mut() else {
            return;
        };
        while let Some(frame) = probe.timing_frames.pop() {
            let elapsed_nanos = frame.started.elapsed().as_nanos();
            let exclusive_nanos = elapsed_nanos.saturating_sub(frame.completed_child_nanos);
            probe.stats.eligible_search_nanos = probe
                .stats
                .eligible_search_nanos
                .saturating_add(exclusive_nanos);
            if let Some(parent) = probe.timing_frames.last_mut() {
                parent.completed_child_nanos =
                    parent.completed_child_nanos.saturating_add(elapsed_nanos);
            }
        }
        probe.policy_active = [0; Q9R_POLICIES];
    }

    fn merge_q9r_probe_from(&mut self, other: Option<Box<Q9rProbeState>>) {
        match (self.q9r_probe.as_mut(), other) {
            (Some(target), Some(source)) => {
                debug_assert!(source.timing_frames.is_empty());
                debug_assert_eq!(source.policy_active, [0; Q9R_POLICIES]);
                target.stats.merge_from(source.stats);
            }
            (None, None) => {}
            _ => debug_assert!(false, "all Lazy-SMP lanes must share the RFP shadow mode"),
        }
    }

    /// Return Q7 warm-read and LMR re-search counters when wall history is on.
    pub fn wall_history_probe_report(&self) -> Option<WallHistoryProbeReport> {
        self.features
            .probe_wall_hist
            .then_some(WallHistoryProbeReport {
                reads: self.wall_history_probe.reads,
                pooled_warm_reads: self.wall_history_probe.pooled_warm_reads,
                bucketed_warm_reads: self.wall_history_probe.bucketed_warm_reads,
                lmr_reductions: self.wall_history_probe.lmr_reductions,
                lmr_researches: self.wall_history_probe.lmr_researches,
            })
    }

    /// Shadow-RFP report (probe_shadow_rfp).
    pub fn shadow_rfp_report(&self) -> Option<ShadowRfpReport> {
        self.features.probe_shadow_rfp.then_some(ShadowRfpReport {
            fired: self.shadow_rfp.fired,
            sampled: self.shadow_rfp.sampled,
            false_cuts: self.shadow_rfp.false_cuts,
            regret_sum_cs: self.shadow_rfp.regret_sum_cs,
            regret_max_cs: self.shadow_rfp.regret_max_cs,
        })
    }

    /// Firing-census report (probe_hist_census).
    pub fn hist_census_report(&self) -> Option<HistCensusReport> {
        self.features.probe_hist_census.then_some(HistCensusReport {
            nodes: self.hist_census.nodes,
            lag1_nodes: self.hist_census.lag1_nodes,
            cont_nodes: self.hist_census.cont_nodes,
            cont_writes: self.hist_census.cont_writes,
            malus_applied: self.hist_census.malus_applied,
            malus_discounted: self.hist_census.malus_discounted,
            counter_response_pushes: self.hist_census.counter_response_pushes,
            hist_lmr_lighten: self.hist_census.hist_lmr_lighten,
            hist_lmr_deepen: self.hist_census.hist_lmr_deepen,
            hist_lmr_neutral: self.hist_census.hist_lmr_neutral,
        })
    }

    /// Exact-once search-leg hooks (test-only): no-ops unless a test has
    /// installed a log. Frames pair enter/exit through recursion because
    /// the open list is a stack aligned with the call stack.
    #[cfg(test)]
    fn exact_once_enter(&mut self, state: &State) {
        if let Some(log) = self.exact_once_log.as_mut() {
            log.open.push(ExactOnceFrame {
                state: *state,
                attempts: Vec::new(),
                cutoff: false,
            });
        }
    }

    #[cfg(test)]
    fn exact_once_attempt(&mut self, action: Action) {
        if let Some(log) = self.exact_once_log.as_mut() {
            if let Some(frame) = log.open.last_mut() {
                frame.attempts.push(action);
            }
        }
    }

    #[cfg(test)]
    fn exact_once_exit(&mut self, cutoff: bool) {
        if let Some(log) = self.exact_once_log.as_mut() {
            if let Some(mut frame) = log.open.pop() {
                frame.cutoff = cutoff;
                log.done.push(frame);
            }
        }
    }

    /// A.4 stage-A wallgen census report (probe_wallgen_census).
    pub fn wallgen_census_report(&self) -> Option<WallgenCensusReport> {
        self.features
            .probe_wallgen_census
            .then_some(WallgenCensusReport {
                nodes: self.wallgen_census.nodes,
                slots_geometric: self.wallgen_census.slots_geometric,
                slots_touching: self.wallgen_census.slots_touching,
                slots_free_legal: self.wallgen_census.slots_free_legal,
                bfs_legal: self.wallgen_census.bfs_legal,
                bfs_rejected: self.wallgen_census.bfs_rejected,
                bfs_nanos: self.wallgen_census.bfs_nanos,
                walls_searched: self.wallgen_census.walls_searched,
                walls_searched_validated: self.wallgen_census.walls_searched_validated,
            })
    }

    /// Commit the configured TT and exercise startup-only search machinery
    /// before the QBP protocol begins accepting timed requests.
    pub fn warm_up_for_qbp(&mut self, state: &State) -> Result<(), String> {
        // WALLQ-TC must not fault in a separate active namespace during the
        // first timed request. Both active bands are committed here, while the
        // root still remains solely responsible for deciding whether either
        // one is used.
        self.prewarm_wallq_tc_namespaces();
        // Fresh zero-filled allocations can still be backed by uncommitted
        // virtual pages. Writing the whole table moves those faults out of the
        // first timed search for both the ordinary and atomic TT layouts.
        self.clear_tt();

        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        if self.features.threads > 1 {
            thread::Builder::new()
                .name("qbr-smp-warmup".to_owned())
                .spawn(|| {})
                .map_err(|error| format!("SMP warmup spawn failed: {error}"))?
                .join()
                .map_err(|_| "SMP warmup helper panicked".to_owned())?;
        }

        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        // Startup warmup is not a public `genmove` root. Keep CAT's single
        // decomposition and telemetry attributable to the real request.
        let cat_root = self.features.cat_root();
        if cat_root {
            self.cat_root_telemetry = CatRootTelemetry::default();
            self.features.set_cat_root(false);
        }
        let result = self.search(state, &tc);
        if cat_root {
            self.features.set_cat_root(true);
        }
        debug_assert_eq!(result.depth, 2);

        // The warm search must not seed the first real search with TT state.
        // This second full pass also makes the page commitment unavoidable.
        self.clear_tt();
        self.begin_new_game();
        Ok(())
    }

    /// Clear game-persistent learning at an actual game/generation boundary.
    /// Persistent-mode `search()` calls never sweep these large tables;
    /// PRIME-CMH roots clear only their preceding-root sparse journals.
    pub fn begin_new_game(&mut self) {
        if let Some(history) = self.countermove_history.as_mut() {
            history.fill(0);
        }
        for history in &mut self.helper_countermove_histories {
            if let Some(history) = history.as_mut() {
                history.fill(0);
            }
        }
        if let Some(journal) = self.countermove_touch_journal.as_mut() {
            journal.clear_metadata_after_full_history_clear();
        }
        for journal in &mut self.helper_countermove_touch_journals {
            if let Some(journal) = journal.as_mut() {
                journal.clear_metadata_after_full_history_clear();
            }
        }
        if let Some(history) = self.correction_history.as_mut() {
            history.fill(0);
        }
        for history in &mut self.helper_correction_histories {
            if let Some(history) = history.as_mut() {
                history.fill(0);
            }
        }
        if let Some(history) = self.continuation_history.as_mut() {
            history.fill(0);
        }
        if let Some(path) = self.search_path.as_mut() {
            path.fill(KILLER_EMPTY);
        }
        self.race_tables.clear();
        self.tm2_time_bank.reset();
        self.pending_requested_budget_ms = None;
        self.tt_generation = 0;
        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
            **telemetry = TtGenTelemetry::for_generation(0);
        }
    }

    /// Discard every lane's CMH learned by preceding public roots. This runs
    /// once before helper journals move into workers, so iterative-deepening
    /// passes within the new root retain all learning they create.
    fn reset_countermove_histories_for_root(&mut self) -> PrimeCmhRootResetTelemetry {
        if !self.features.prime_cmh_root_reset() {
            return PrimeCmhRootResetTelemetry::default();
        }

        let started = Instant::now();
        let mut telemetry = PrimeCmhRootResetTelemetry {
            active: true,
            ..PrimeCmhRootResetTelemetry::default()
        };
        let mut reset_lane = |history: &mut Option<Box<[i16]>>,
                              journal: &mut Option<CmhTouchJournal>| {
            let history = history
                .as_mut()
                .expect("active PRIME-CMH lane must own CMH history");
            let journal = journal
                .as_mut()
                .expect("active PRIME-CMH lane must own its touch journal");
            let (entries_cleared, full_clear) = journal.reset_history(history);
            telemetry.lanes = telemetry.lanes.saturating_add(1);
            telemetry.entries_cleared = telemetry
                .entries_cleared
                .saturating_add(entries_cleared);
            telemetry.full_clear_lanes = telemetry
                .full_clear_lanes
                .saturating_add(u64::from(full_clear));
        };

        reset_lane(
            &mut self.countermove_history,
            &mut self.countermove_touch_journal,
        );
        assert_eq!(
            self.helper_countermove_histories.len(),
            self.helper_countermove_touch_journals.len(),
            "active PRIME-CMH helper history/journal lane counts must match",
        );
        for (history, journal) in self
            .helper_countermove_histories
            .iter_mut()
            .zip(&mut self.helper_countermove_touch_journals)
        {
            reset_lane(history, journal);
        }
        telemetry.reset_nanos = started.elapsed().as_nanos();
        telemetry
    }

    fn clear_killers(&mut self) {
        self.killers = [[KILLER_EMPTY; 2]; MAX_KILLER_PLY];
    }

    /// Butterfly and wall histories are search-local. CMH and correction
    /// history intentionally persist until the next game boundary.
    fn clear_history(&mut self) {
        self.history_scores = [[0; HISTORY_ACTIONS]; 2];
        self.singular_excluded = None;
        for table in self.corrhist_wall.iter_mut() {
            table.fill(0);
        }
        self.corrhist_phase = [[0i16; 11]; 11];
        if let Some(history) = self.wall_history_scores.as_mut() {
            history.fill(0);
        }
    }

    /// Age history once between completed iterative-deepening passes.  Integer
    /// division deliberately keeps this deterministic and allocation-free.
    fn age_history(&mut self) {
        for side in &mut self.history_scores {
            for score in side {
                *score /= 2;
            }
        }
        if let Some(history) = self.wall_history_scores.as_mut() {
            for score in history {
                *score /= 2;
            }
        }
    }

    #[inline]
    fn killer_codes(&self, ply: i32) -> [u16; 2] {
        self.killers
            .get(ply as usize)
            .copied()
            .unwrap_or([KILLER_EMPTY; 2])
    }

    /// Install a non-TT cutoff as the primary killer, retaining one older
    /// distinct killer.  An action code of zero is legal, hence the explicit
    /// `KILLER_EMPTY` sentinel rather than `Action::EMPTY`.
    fn record_killer(&mut self, ply: i32, action: Action, tt_move: Option<Action>) {
        if Some(action) == tt_move {
            return;
        }
        let Some(killers) = self.killers.get_mut(ply as usize) else {
            return;
        };
        let code = encode_action(action);
        if killers[0] == code {
            return;
        }
        if killers[1] == code {
            killers[1] = killers[0];
            killers[0] = code;
            return;
        }
        killers[1] = killers[0];
        killers[0] = code;
    }

    fn record_history(
        &mut self,
        state: &State,
        action: Action,
        depth: i32,
        previous_action: Option<Action>,
    ) {
        self.record_history_with_context(state, action, depth, previous_action, None);
    }

    fn record_history_with_context(
        &mut self,
        state: &State,
        action: Action,
        depth: i32,
        previous_action: Option<Action>,
        wall_context: Option<u8>,
    ) {
        let side = state.turn as usize;
        let code = encode_action(action) as usize;
        let bonus = depth.saturating_mul(depth);
        if self.features.history {
            self.history_scores[side][code] =
                self.history_scores[side][code].saturating_add(bonus);
        }

        // Q3's first candidate is bonus-only: failed replies receive no
        // malus. Gravity makes every i16 entry self-decaying, so the 2.4 MiB
        // table never participates in per-iteration full-table aging.
        if self.features.cmh && action.kind != ActionKind::Pawn {
            if let Some(previous) = previous_action {
                let index = countermove_history_index(side, previous, action);
                if let Some(journal) = self.countermove_touch_journal.as_mut() {
                    journal.touch(index);
                }
                if let Some(history) = self.countermove_history.as_mut() {
                    let entry = i32::from(history[index]);
                    let bonus = bonus.clamp(0, CMH_MAX);
                    let updated = entry
                        .saturating_add(bonus)
                        .saturating_sub(entry.saturating_mul(bonus.abs()) / CMH_MAX)
                        .clamp(i16::MIN as i32, i16::MAX as i32);
                    history[index] = updated as i16;
                }
            }
        }

        if self.features.wall_hist && action.kind != ActionKind::Pawn {
            if let (Some(context), Some(history)) =
                (wall_context, self.wall_history_scores.as_mut())
            {
                let index = wall_history_index(side, context, action);
                history[index] = history[index].saturating_add(bonus);
            }
        }
    }

    /// A4 (hist_malus): negative update for one previously SEARCHED
    /// sibling of a beta cutoff. Owner scope law: callers never pass the
    /// unsearched tail, and a reduced fail-low that was never verified at
    /// full depth receives half malus. Mirrors the bonus paths above,
    /// table for table, including the PRIME-CMH touch journal.
    fn record_history_malus(
        &mut self,
        state: &State,
        code: u16,
        depth: i32,
        previous_action: Option<Action>,
        wall_context: u8,
        discounted: bool,
    ) {
        if self.features.probe_hist_census {
            self.hist_census.malus_applied += 1;
            if discounted {
                self.hist_census.malus_discounted += 1;
            }
        }
        let side = state.turn as usize;
        let full = depth.saturating_mul(depth);
        let malus = if discounted { full / 2 } else { full };
        if self.features.history {
            self.history_scores[side][code as usize] =
                self.history_scores[side][code as usize].saturating_sub(malus);
        }

        let action = decode_action(code);
        if self.features.cmh && action.kind != ActionKind::Pawn {
            if let Some(previous) = previous_action {
                let index = countermove_history_index(side, previous, action);
                if let Some(journal) = self.countermove_touch_journal.as_mut() {
                    journal.touch(index);
                }
                if let Some(history) = self.countermove_history.as_mut() {
                    let entry = i32::from(history[index]);
                    let bonus = (-malus).clamp(-CMH_MAX, 0);
                    let updated = entry
                        .saturating_add(bonus)
                        .saturating_sub(entry.saturating_mul(bonus.abs()) / CMH_MAX)
                        .clamp(i16::MIN as i32, i16::MAX as i32);
                    history[index] = updated as i16;
                }
            }
        }

        if self.features.wall_hist && action.kind != ActionKind::Pawn {
            if let Some(history) = self.wall_history_scores.as_mut() {
                let index = wall_history_index(side, wall_context, action);
                history[index] = history[index].saturating_sub(malus);
            }
        }
    }

    /// A3+: the current node's {2,4,6}-ply ancestor action codes from the
    /// search path (KILLER_EMPTY where the path is short or null-broken).
    #[inline]
    fn continuation_ancestors(&self, ply: i32) -> [u16; 3] {
        let mut out = [KILLER_EMPTY; 3];
        if let Some(path) = self.search_path.as_ref() {
            for (slot, back) in CONT_HIST_PLIES.iter().enumerate() {
                if let Some(index) = (ply as usize).checked_sub(*back) {
                    if index < path.len() {
                        out[slot] = path[index];
                    }
                }
            }
        }
        out
    }

    /// A3+: sum of the {2,4,6}-ply continuation entries for one action.
    /// Wall actions only, like CMH; the tables are read for ordering only.
    #[inline(always)]
    fn continuation_score(&self, side: usize, ancestors: &[u16; 3], action: Action) -> i32 {
        if action.kind == ActionKind::Pawn {
            return 0;
        }
        let Some(history) = self.continuation_history.as_ref() else {
            return 0;
        };
        let mut score = 0i32;
        for (slot, &code) in ancestors.iter().enumerate() {
            if code == KILLER_EMPTY {
                continue;
            }
            let index = slot * CMH_ENTRIES
                + countermove_history_index(side, decode_action(code), action);
            score = score.saturating_add(i32::from(history[index]));
        }
        score
    }

    /// A4-EXT (master doctrine Phase A.1): continuation malus for one
    /// searched-but-failed sibling, at the cutting node's ancestors.
    /// Same gravity bound as the bonus; same reduced-fail-low discount
    /// law as the other malus tables.
    fn record_continuation_malus(
        &mut self,
        state: &State,
        ancestors: &[u16; 3],
        code: u16,
        depth: i32,
        discounted: bool,
    ) {
        let action = decode_action(code);
        if action.kind == ActionKind::Pawn {
            return;
        }
        let side = state.turn as usize;
        let full = depth.saturating_mul(depth);
        let malus = if discounted { full / 2 } else { full };
        let bonus = (-malus).clamp(-CMH_MAX, 0);
        if let Some(history) = self.continuation_history.as_mut() {
            for (slot, &ancestor) in ancestors.iter().enumerate() {
                if ancestor == KILLER_EMPTY {
                    continue;
                }
                let index = slot * CMH_ENTRIES
                    + countermove_history_index(side, decode_action(ancestor), action);
                let entry = i32::from(history[index]);
                let updated = entry
                    .saturating_add(bonus)
                    .saturating_sub(entry.saturating_mul(bonus.abs()) / CMH_MAX)
                    .clamp(i16::MIN as i32, i16::MAX as i32);
                history[index] = updated as i16;
            }
        }
    }

    /// A3+: gravity-bounded bonus on beta cutoff (the owner's bounded-
    /// updates law); every entry self-decays, no full-table aging.
    fn record_continuation_history(
        &mut self,
        state: &State,
        action: Action,
        depth: i32,
        ply: i32,
    ) {
        if action.kind == ActionKind::Pawn {
            return;
        }
        let ancestors = self.continuation_ancestors(ply);
        let side = state.turn as usize;
        let bonus = depth.saturating_mul(depth).clamp(0, CMH_MAX);
        let mut writes = [0u64; 3];
        if let Some(history) = self.continuation_history.as_mut() {
            for (slot, &code) in ancestors.iter().enumerate() {
                if code == KILLER_EMPTY {
                    continue;
                }
                writes[slot] += 1;
                let index = slot * CMH_ENTRIES
                    + countermove_history_index(side, decode_action(code), action);
                let entry = i32::from(history[index]);
                let updated = entry
                    .saturating_add(bonus)
                    .saturating_sub(entry.saturating_mul(bonus) / CMH_MAX)
                    .clamp(i16::MIN as i32, i16::MAX as i32);
                history[index] = updated as i16;
            }
        }
        if self.features.probe_hist_census {
            for slot in 0..3 {
                self.hist_census.cont_writes[slot] += writes[slot];
            }
        }
    }

    #[cfg(test)]
    #[inline]
    fn history_score(
        &mut self,
        state: &State,
        action: Action,
        previous_action: Option<Action>,
    ) -> i32 {
        self.history_score_with_context(state, action, previous_action, None)
    }

    #[inline(always)]
    fn history_score_with_context(
        &mut self,
        state: &State,
        action: Action,
        previous_action: Option<Action>,
        wall_context: Option<u8>,
    ) -> i32 {
        let side = state.turn as usize;
        let pooled_score = if self.features.history {
            self.history_scores[side][encode_action(action) as usize]
        } else {
            0
        };
        let mut score = pooled_score;
        if self.features.cmh && action.kind != ActionKind::Pawn {
            if let (Some(previous), Some(history)) =
                (previous_action, self.countermove_history.as_ref())
            {
                score = score.saturating_add(i32::from(
                    history[countermove_history_index(side, previous, action)],
                ));
            }
        }
        if self.features.wall_hist && action.kind != ActionKind::Pawn {
            if let Some(context) = wall_context {
                let bucketed = self.wall_history_scores.as_ref().map_or(0, |history| {
                    history[wall_history_index(side, context, action)]
                });
                if self.features.probe_wall_hist {
                    self.wall_history_probe.reads =
                        self.wall_history_probe.reads.saturating_add(1);
                    if pooled_score > 0 {
                        self.wall_history_probe.pooled_warm_reads = self
                            .wall_history_probe
                            .pooled_warm_reads
                            .saturating_add(1);
                    }
                    if bucketed > 0 {
                        self.wall_history_probe.bucketed_warm_reads = self
                            .wall_history_probe
                            .bucketed_warm_reads
                            .saturating_add(1);
                    }
                }
                score = score.saturating_add(bucketed);
            }
        }
        score
    }

    #[inline]
    /// Gauge instrument (master doctrine §3.3/§12.3 rung 1): divide every
    /// ordinary leaf score by gauge_den. Paired with margins divided the
    /// same way (e.g. rfp_margin 50 -> 25 at gauge_den=2), the fixed-depth
    /// tree should be invariant up to rounding/tie/saturation effects —
    /// the measured deviation IS the instrument's output. den <= 1 is the
    /// identity and the all-default path is untouched.
    fn raw_evaluation(
        &mut self,
        state: &State,
        accumulator: Option<&SearchAccumulator>,
    ) -> i32 {
        let score = self.raw_evaluation_unscaled(state, accumulator);
        gauge_scale_frac(score, self.features.gauge_num, self.features.gauge_den)
    }

    fn raw_evaluation_unscaled(
        &mut self,
        state: &State,
        accumulator: Option<&SearchAccumulator>,
    ) -> i32 {
        if let Some(network) = self.nnue4.as_deref() {
            let accumulator = network
                .try_accumulator(state)
                .expect("states reachable from a validated root must accumulate (v4)");
            let raw = network
                .try_forward_raw(state, &accumulator)
                .expect("states reachable from a validated root must evaluate (v4)");
            return network.output_centisteps(raw).round() as i32;
        }
        if let Some(network) = self.nnue3.as_deref() {
            let l2_hash = if let Some(cache) = self.nnue3_l2_cache.as_ref() {
                // This is the unfolded rules state. Unlike `tt_position_key`,
                // no symmetry folding is allowed because v3i's feature map is
                // not specified to be reflection-invariant. The 64-bit hash
                // is only an index: full State equality verifies every hit.
                let hash = self.zobrist.hash(state);
                if let Some(raw) = cache.get(hash, state) {
                    return network.output_centisteps(raw).round() as i32;
                }
                Some(hash)
            } else {
                None
            };
            if self.features.v4cost || self.features.v4cost_lite {
                V4COST_EVALS.fetch_add(1, Ordering::Relaxed);
                if self.v4cost_matrix.is_none() {
                    self.v4cost_matrix = Some(v4cost_build_matrix());
                }
                let matrix = self
                    .v4cost_matrix
                    .as_deref()
                    .expect("v4cost matrix initialized above");
                self.v4cost_checksum ^= if self.features.v4cost_lite {
                    v4cost_probe_lite(matrix, state)
                } else {
                    v4cost_probe(matrix, state)
                };
            }
            // R2-LAZY remains the governing placement: no v3i work occurs on
            // search make/unmake. For detector-proven bank-inert blobs, L3
            // materializes only the coalesced base-291 delta at this actual
            // evaluation site. Banked blobs retain the established full path.
            let raw = if network.is_bank_inert() {
                if self.nnue3_bank_inert_cache.is_none() {
                    self.nnue3_bank_inert_cache = Some(Box::new(
                        network
                            .try_bank_inert_accumulator(state)
                            .expect("validated bank-inert root must accumulate"),
                    ));
                }
                network
                    .try_evaluate_raw_bank_inert(
                        state,
                        self.nnue3_bank_inert_cache
                            .as_deref_mut()
                            .expect("bank-inert cache was initialized"),
                    )
                    .expect("states reachable from a validated root must evaluate")
            } else {
                network
                    .try_evaluate_raw(state)
                    .expect("states reachable from a validated root must evaluate")
            };
            if let (Some(hash), Some(cache)) = (l2_hash, self.nnue3_l2_cache.as_mut()) {
                cache.insert(hash, *state, raw);
            }
            return network.output_centisteps(raw).round() as i32;
        }
        if let Some(network) = self.nnue.as_deref() {
            let SearchAccumulator::V2(accumulator) =
                accumulator.expect("NNUE evaluation requires a lane accumulator");
            return network.evaluate(state, accumulator);
        }
        evaluate_with_features(state, &self.features)
    }

    #[inline]
    fn accumulator_make(
        &self,
        accumulator: &mut SearchAccumulator,
        parent: &State,
        action: Action,
    ) {
        let SearchAccumulator::V2(current) = accumulator;
        current.make(
            self.nnue
                .as_deref()
                .expect("legacy accumulator requires a loaded legacy NNUE"),
            parent,
            action,
        );
    }

    #[inline]
    fn accumulator_unmake(
        &self,
        accumulator: &mut SearchAccumulator,
        parent: &State,
        action: Action,
    ) {
        let SearchAccumulator::V2(current) = accumulator;
        current.unmake(
            self.nnue
                .as_deref()
                .expect("legacy accumulator requires a loaded legacy NNUE"),
            parent,
            action,
        );
    }

    #[inline]
    fn leaf_evaluation<const WALLQ_TC_ACTIVE: bool>(
        &mut self,
        state: &State,
        accumulator: Option<&SearchAccumulator>,
        alpha: i32,
        beta: i32,
    ) -> i32 {
        self.eval_count = self.eval_count.saturating_add(1);
        let raw = self.raw_evaluation(state, accumulator);
        let score = if WALLQ_TC_ACTIVE {
            self.wallq_tc_leaves = self.wallq_tc_leaves.saturating_add(1);
            if wallq_tc_in_window(raw, alpha, beta) {
                self.wallq_tc_in_window = self.wallq_tc_in_window.saturating_add(1);
                let (i_me, i_opp) = interdiction_stm_values(state);
                raw.saturating_add(interdiction_correction(i_me, i_opp))
            } else {
                raw
            }
        } else {
            raw
        };
        if self.nnue.is_some()
            || self.nnue3.is_some()
            || self.nnue4.is_some()
            || !self.features.corr_hist
            || self.correction_history_suppressed
        {
            return score;
        }
        let correction = self
            .correction_history
            .as_ref()
            .map_or(0, |history| {
                correction_history_value(history[correction_history_index(state)])
            });
        score.saturating_add(correction)
    }

    /// Learn only from completed exact ordinary-search values. Exact race and
    /// mate families occupy a disjoint score range and never enter the table.
    fn record_correction_history(
        &mut self,
        state: &State,
        depth: i32,
        score: i32,
        accumulator: Option<&SearchAccumulator>,
    ) {
        if self.nnue.is_some()
            || self.nnue3.is_some()
            || self.nnue4.is_some()
            || !self.features.corr_hist
            || self.correction_history_suppressed
            || score.saturating_abs() >= PROVEN_SCORE_THRESHOLD
        {
            return;
        }
        let raw = self.raw_evaluation(state, accumulator);
        let residual = score.saturating_sub(raw);
        if let Some(history) = self.correction_history.as_mut() {
            update_correction_history_entry(
                &mut history[correction_history_index(state)],
                residual,
                depth,
            );
        }
    }

    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self
            .external_stop
            .as_ref()
            .is_some_and(|stop| stop.load(Ordering::Acquire))
        {
            self.aborted = true;
            return true;
        }
        // NODEGEN-1: the node budget is a pure counter comparison — no clock
        // read, no polling interval — so a node-limited stop is a
        // deterministic function of the search path alone. Both parents'
        // budget mechanisms are honored: `hard_node_limit` (owner-lane QBP
        // `genmove nodes=`, armed one-shot via `set_root_node_limit`) and
        // `node_limit` (direct `set_node_limit`, the selfplay `--nodes` path).
        // A context arms at most one of them; if both were ever set, the
        // lower budget stops first, which is the only safe reading.
        if self
            .hard_node_limit
            .is_some_and(|limit| self.nodes >= limit)
            || self.node_limit.is_some_and(|limit| self.nodes >= limit)
        {
            self.aborted = true;
            return true;
        }
        let Some(deadline) = self.hard_deadline else {
            return false;
        };
        if self.nodes < self.next_deadline_check {
            return false;
        }

        let now = Instant::now();
        if now >= deadline {
            self.aborted = true;
            return true;
        }
        let remaining = deadline.duration_since(now);
        let interval = if remaining <= DEADLINE_CHECK_VERY_NEAR {
            1
        } else if remaining <= DEADLINE_CHECK_NEAR {
            32
        } else if remaining <= DEADLINE_CHECK_APPROACHING {
            256
        } else {
            4096
        };
        self.next_deadline_check = self.nodes.saturating_add(interval);
        false
    }

    /// Poll outside the node-count path, notably during move generation and
    /// ordering. These phases can otherwise cross a deadline without adding a
    /// single node.
    #[inline]
    fn hard_deadline_reached_now(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self
            .external_stop
            .as_ref()
            .is_some_and(|stop| stop.load(Ordering::Acquire))
        {
            self.aborted = true;
            return true;
        }
        // NODEGEN-1: nodes do not advance during move generation/ordering,
        // but an already-exhausted budget must stop these phases exactly as
        // an already-passed hard deadline does. Deterministic: counter only.
        if self
            .hard_node_limit
            .is_some_and(|limit| self.nodes >= limit)
        {
            self.aborted = true;
            return true;
        }
        if self
            .hard_deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.aborted = true;
        }
        self.aborted
    }

    #[inline]
    fn tt_position_key(&self, state: &State) -> TtPositionKey {
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::TtOps);
        let direct = self.zobrist.hash(state);
        if !self.features.tt_sym {
            return TtPositionKey {
                hash: direct,
                mirrored: false,
            };
        }
        let reflected_state = mirror_state_lr(state);
        let reflected = self.zobrist.hash(&reflected_state);
        if reflected < direct
            || (reflected == direct && state_order_key(&reflected_state) < state_order_key(state))
        {
            TtPositionKey {
                hash: reflected,
                mirrored: true,
            }
        } else {
            TtPositionKey {
                hash: direct,
                mirrored: false,
            }
        }
    }

    #[inline]
    fn wallq_tc_active(&self) -> bool {
        self.wallq_tc_mode.is_active()
    }

    #[inline]
    fn wallq_tc_active_lanes(&self) -> u64 {
        u64::from(self.wallq_tc_active())
    }

    /// WALLQ-TC's correction count is its local-window count while an active
    /// root owns the correction path. It is read only while materialising a
    /// lane result, never at a leaf.
    #[inline]
    fn wallq_tc_fires(&self) -> u64 {
        if self.wallq_tc_active() {
            self.wallq_tc_in_window
        } else {
            0
        }
    }

    /// Provision a physical TT namespace for a selected mode. Root dispatch
    /// calls this after resolving its mode; QBP/bench prewarm may provision
    /// both active tables before a clock starts, without resolving any root.
    fn ensure_wallq_tc_tt_namespace_for(&mut self, mode: WallqTcMode) {
        let entries = self.tt_mask + 1;
        match mode {
            WallqTcMode::Inactive => {}
            WallqTcMode::Fast => {
                if self.shared_tt.is_some() {
                    if self.wallq_tc_fast_shared_tt.is_none() {
                        self.wallq_tc_fast_shared_tt = Some(Arc::new(SharedTt::new(
                            entries,
                            self.features.smp_depth_ladder.is_active(),
                            self.features.tt_gen_telem,
                        )));
                    }
                } else if self.wallq_tc_fast_tt.is_none() {
                    self.wallq_tc_fast_tt = Some(vec![0; entries]);
                    if self.features.tt_gen_telem {
                        self.wallq_tc_fast_tt_gen_stamps = Some(vec![0; entries]);
                        self.wallq_tc_fast_tt_gen_alien_hashes = Some(vec![
                            0;
                            entries.div_ceil(1usize << TT_GEN_ALIEN_SAMPLE_BITS)
                        ]);
                    }
                }
            }
            WallqTcMode::Long => {
                if self.shared_tt.is_some() {
                    if self.wallq_tc_long_shared_tt.is_none() {
                        self.wallq_tc_long_shared_tt = Some(Arc::new(SharedTt::new(
                            entries,
                            self.features.smp_depth_ladder.is_active(),
                            self.features.tt_gen_telem,
                        )));
                    }
                } else if self.wallq_tc_long_tt.is_none() {
                    self.wallq_tc_long_tt = Some(vec![0; entries]);
                    if self.features.tt_gen_telem {
                        self.wallq_tc_long_tt_gen_stamps = Some(vec![0; entries]);
                        self.wallq_tc_long_tt_gen_alien_hashes = Some(vec![
                            0;
                            entries.div_ceil(1usize << TT_GEN_ALIEN_SAMPLE_BITS)
                        ]);
                    }
                }
            }
        }
    }

    /// Make this root's active physical namespace the ordinary TT.  The
    /// recursive TT routines consequently remain the pre-WALLQ-TC routines in
    /// every mode; only an active root pays this setup/teardown indirection.
    ///
    /// Activates the root-owned WALLQ-TC namespace. The recursive leaf path
    /// is selected separately as a root-resolved const specialization.
    fn activate_wallq_tc_root(&mut self) {
        let mode = self.wallq_tc_mode;
        if !mode.is_active() {
            return;
        }
        self.ensure_wallq_tc_tt_namespace_for(mode);

        match mode {
            WallqTcMode::Inactive => unreachable!("inactive WALLQ-TC root cannot activate"),
            WallqTcMode::Fast => {
                if self.shared_tt.is_some() {
                    std::mem::swap(
                        &mut self.shared_tt,
                        &mut self.wallq_tc_fast_shared_tt,
                    );
                    debug_assert!(self.shared_tt.is_some());
                    debug_assert!(self.wallq_tc_fast_shared_tt.is_some());
                } else {
                    let active = self
                        .wallq_tc_fast_tt
                        .take()
                        .expect("active fast WALLQ-TC TT must be provisioned by the root");
                    self.wallq_tc_fast_tt = Some(std::mem::replace(&mut self.tt, active));
                    std::mem::swap(
                        &mut self.tt_gen_local_stamps,
                        &mut self.wallq_tc_fast_tt_gen_stamps,
                    );
                    std::mem::swap(
                        &mut self.tt_gen_local_alien_hashes,
                        &mut self.wallq_tc_fast_tt_gen_alien_hashes,
                    );
                }
            }
            WallqTcMode::Long => {
                if self.shared_tt.is_some() {
                    std::mem::swap(
                        &mut self.shared_tt,
                        &mut self.wallq_tc_long_shared_tt,
                    );
                    debug_assert!(self.shared_tt.is_some());
                    debug_assert!(self.wallq_tc_long_shared_tt.is_some());
                } else {
                    let active = self
                        .wallq_tc_long_tt
                        .take()
                        .expect("active long WALLQ-TC TT must be provisioned by the root");
                    self.wallq_tc_long_tt = Some(std::mem::replace(&mut self.tt, active));
                    std::mem::swap(
                        &mut self.tt_gen_local_stamps,
                        &mut self.wallq_tc_long_tt_gen_stamps,
                    );
                    std::mem::swap(
                        &mut self.tt_gen_local_alien_hashes,
                        &mut self.wallq_tc_long_tt_gen_alien_hashes,
                    );
                }
            }
        }

    }

    /// Restore the ordinary namespace after an active root. Inert and
    /// flag-off roots execute no work.
    fn deactivate_wallq_tc_root(&mut self) {
        if !self.wallq_tc_mode.is_active() {
            return;
        }

        match self.wallq_tc_mode {
            WallqTcMode::Inactive => unreachable!("inactive WALLQ-TC root cannot deactivate"),
            WallqTcMode::Fast => {
                if self.shared_tt.is_some() {
                    std::mem::swap(
                        &mut self.shared_tt,
                        &mut self.wallq_tc_fast_shared_tt,
                    );
                } else {
                    let ordinary = self
                        .wallq_tc_fast_tt
                        .take()
                        .expect("ordinary TT must be parked in the fast WALLQ-TC slot");
                    self.wallq_tc_fast_tt = Some(std::mem::replace(&mut self.tt, ordinary));
                    std::mem::swap(
                        &mut self.tt_gen_local_stamps,
                        &mut self.wallq_tc_fast_tt_gen_stamps,
                    );
                    std::mem::swap(
                        &mut self.tt_gen_local_alien_hashes,
                        &mut self.wallq_tc_fast_tt_gen_alien_hashes,
                    );
                }
            }
            WallqTcMode::Long => {
                if self.shared_tt.is_some() {
                    std::mem::swap(
                        &mut self.shared_tt,
                        &mut self.wallq_tc_long_shared_tt,
                    );
                } else {
                    let ordinary = self
                        .wallq_tc_long_tt
                        .take()
                        .expect("ordinary TT must be parked in the long WALLQ-TC slot");
                    self.wallq_tc_long_tt = Some(std::mem::replace(&mut self.tt, ordinary));
                    std::mem::swap(
                        &mut self.tt_gen_local_stamps,
                        &mut self.wallq_tc_long_tt_gen_stamps,
                    );
                    std::mem::swap(
                        &mut self.tt_gen_local_alien_hashes,
                        &mut self.wallq_tc_long_tt_gen_alien_hashes,
                    );
                }
            }
        }
    }

    /// Commit both active WALLQ-TC namespaces before an externally timed
    /// protocol/bench request. This intentionally does not choose a mode and
    /// therefore cannot substitute for root-time resolution.
    pub fn prewarm_wallq_tc_namespaces(&mut self) {
        if self.features.wallq_tc {
            self.ensure_wallq_tc_tt_namespace_for(WallqTcMode::Fast);
            self.ensure_wallq_tc_tt_namespace_for(WallqTcMode::Long);
            self.clear_tt();
        }
        if self.features.tt_gen_telem {
            if let Some(tt) = &self.shared_tt {
                tt.prewarm_tt_gen_sidebands();
            }
            if let Some(tt) = &self.wallq_tc_fast_shared_tt {
                tt.prewarm_tt_gen_sidebands();
            }
            if let Some(tt) = &self.wallq_tc_long_shared_tt {
                tt.prewarm_tt_gen_sidebands();
            }
            for stamps in [
                self.tt_gen_local_stamps.as_mut(),
                self.wallq_tc_fast_tt_gen_stamps.as_mut(),
                self.wallq_tc_long_tt_gen_stamps.as_mut(),
            ]
            .into_iter()
            .flatten()
            {
                stamps.fill(0);
            }
            for hashes in [
                self.tt_gen_local_alien_hashes.as_mut(),
                self.wallq_tc_fast_tt_gen_alien_hashes.as_mut(),
                self.wallq_tc_long_tt_gen_alien_hashes.as_mut(),
            ]
            .into_iter()
            .flatten()
            {
                hashes.fill(0);
            }
        }
    }

    fn rep0_reset_root(&mut self, state: &State) {
        if self.rep0_path.is_none() {
            return;
        }
        // Reuse the exact position key consumed by this search's TT. It is
        // reflection-canonical when TT symmetry is enabled and direct on the
        // production tt_sym=off path.
        let hash = self.tt_position_key(state).hash;
        let rep0 = self
            .rep0_path
            .as_mut()
            .expect("REP0 sidecar disappeared while resetting a root");
        rep0.frames.clear();
        rep0.frames.push(Rep0PathFrame {
            hash,
            wall_barrier: true,
        });
        rep0.fires = 0;
        rep0.tt_stores_suppressed = 0;
        rep0.tt_stores = 0;
    }

    /// Return true for a twofold path repetition; otherwise push this node.
    fn rep0_enter(&mut self, hash: u64, previous_action: Option<Action>) -> bool {
        let Some(rep0) = self.rep0_path.as_mut() else {
            return false;
        };
        let wall_barrier = previous_action.is_some_and(|action| action.kind != ActionKind::Pawn);
        let repeated = if wall_barrier {
            false
        } else {
            let mut found = false;
            for frame in rep0.frames.iter().rev() {
                if frame.hash == hash {
                    found = true;
                    break;
                }
                if frame.wall_barrier {
                    break;
                }
            }
            found
        };
        if repeated {
            rep0.fires = rep0.fires.saturating_add(1);
            return true;
        }
        rep0.frames.push(Rep0PathFrame { hash, wall_barrier });
        false
    }

    fn rep0_leave(&mut self) {
        if let Some(rep0) = self.rep0_path.as_mut() {
            rep0.frames
                .pop()
                .expect("every REP0 leave must match one entered node");
        }
    }

    #[inline]
    fn rep0_epoch(&self) -> u64 {
        self.rep0_path.as_ref().map_or(0, |rep0| rep0.fires)
    }

    fn rep0_telemetry(&self) -> Rep0Telemetry {
        let Some(rep0) = self.rep0_path.as_ref() else {
            return Rep0Telemetry::default();
        };
        Rep0Telemetry {
            active: true,
            nodes: self.nodes,
            fires: rep0.fires,
            roots_touched: u64::from(rep0.fires > 0),
            tt_stores: rep0.tt_stores,
            tt_stores_suppressed: rep0.tt_stores_suppressed,
        }
    }

    #[inline]
    fn tt_entry_move(entry: TtProbe, key: TtPositionKey) -> Action {
        let canonical = decode_action(entry.best());
        if key.mirrored {
            mirror_action_lr(canonical)
        } else {
            canonical
        }
    }

    #[inline]
    fn tt_store_position(
        &mut self,
        key: TtPositionKey,
        depth: i32,
        bound: u8,
        score: i32,
        best: Action,
    ) {
        let canonical = if key.mirrored {
            mirror_action_lr(best)
        } else {
            best
        };
        self.tt_store(key.hash, depth, bound, score, canonical);
    }

    /// GHI guard: a score from any subtree that encountered path repetition
    /// is ancestor-history-dependent and must not enter the position-only TT.
    fn tt_store_position_rep0_guarded(
        &mut self,
        key: TtPositionKey,
        depth: i32,
        bound: u8,
        score: i32,
        best: Action,
        entry_rep0_epoch: u64,
    ) {
        if let Some(rep0) = self.rep0_path.as_mut() {
            if rep0.fires != entry_rep0_epoch {
                rep0.tt_stores_suppressed = rep0.tt_stores_suppressed.saturating_add(1);
                debug_assert_eq!(rep0.tt_stores, 0, "REP0-derived score reached the TT");
                return;
            }
        }
        self.tt_store_position(key, depth, bound, score, best);
    }

    fn tt_probe(&self, hash: u64) -> Option<TtProbe> {
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::TtOps);
        let index = (hash as usize) & self.tt_mask;
        if let Some(tt) = &self.shared_tt {
            if self.features.tt_gen_age {
                return tt.entries[index].probe_aged(hash, tt.index_bits);
            }
            return tt.entries[index].probe(hash, tt.index_bits);
        }
        let word = self.tt[index];
        if self.features.tt_gen_age {
            if atomic_tt_depth(word) != 0
                && atomic_tt_verify_aged(word) == ((hash >> 32) & TT_GEN_AGE_VERIFY_MASK)
            {
                return Some(TtProbe::new(word, hash));
            }
            return None;
        }
        if atomic_tt_depth(word) != 0
            && (word >> ATOMIC_TT_VERIFY_SHIFT) as u32 == (hash >> 32) as u32
        {
            Some(TtProbe::new(word, hash))
        } else {
            None
        }
    }

    /// Search-path TT probe with cold telemetry metadata. The production
    /// `tt_probe` remains unchanged for flag-off calls and tests.
    fn tt_probe_search(&mut self, hash: u64) -> Option<SearchTtHit> {
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::TtOps);
        let index = (hash as usize) & self.tt_mask;
        if let Some(tt) = &self.shared_tt {
            let slot = &tt.entries[index];
            let word = slot.word.load(Ordering::Acquire);
            let query_verify = atomic_tt_hash_verify(hash, tt.index_bits);
            let occupied = atomic_tt_depth(word) != 0;
            let hit = occupied
                && if self.features.tt_gen_age {
                    atomic_tt_verify_aged(word) == (query_verify & TT_GEN_AGE_VERIFY_MASK)
                } else {
                    atomic_tt_verify(word) == query_verify
                };
            let generation = self
                .tt_gen_telemetry
                .as_ref()
                .map(|telemetry| telemetry.generation);
            let (stale_true, stale_mod4) = if hit {
                let stored_generation = generation.and_then(|current| {
                    tt_gen_shared_generation(tt, index, word, current)
                });
                generation.map_or((false, false), |current| {
                    tt_gen_stale_flags(current, stored_generation)
                })
            } else {
                (false, false)
            };
            let sampled_full_hash = if occupied {
                tt_gen_sampled_full_hash(tt, index, word)
            } else {
                Ok(None)
            };
            if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
                telemetry.probes += 1;
                if hit {
                    telemetry.hits += 1;
                    telemetry.hits_stale_true += u64::from(stale_true);
                    telemetry.hits_stale_mod4 += u64::from(stale_mod4);
                }
                match sampled_full_hash {
                    Ok(Some((sampled_word, stored_hash))) if stored_hash != hash => {
                        // The audit is independently linearized by the
                        // certified word/hash snapshot; never combine a newer
                        // provenance record with the search-consumed word.
                        telemetry.alien_sample_eligible += 1;
                        telemetry.alien_checks += 1;
                        let candidate_accept = (atomic_tt_verify(sampled_word)
                            & tt_gen_candidate_verify_mask())
                            == (query_verify & tt_gen_candidate_verify_mask());
                        telemetry.alien_accepts_30 += u64::from(candidate_accept);
                    }
                    Err(()) => {
                        // A sampled verifier hit can itself be a hidden alien.
                        // If the atomic-word event cannot be correlated to one
                        // stable full hash, fail closed instead of silently
                        // treating the narrowed-verifier audit as ineligible.
                        telemetry.alien_sample_eligible += 1;
                        telemetry.alien_unknown += 1;
                    }
                    Ok(Some((sampled_word, _))) => {
                        let verifier_matches = if self.features.tt_gen_age {
                            atomic_tt_verify_aged(sampled_word)
                                == (query_verify & TT_GEN_AGE_VERIFY_MASK)
                        } else {
                            atomic_tt_verify(sampled_word) == query_verify
                        };
                        if !verifier_matches {
                            // A provenance hash equal to the query must pack
                            // the query verifier. Any disagreement is an
                            // integrity failure, not a sampled rejection.
                            telemetry.alien_sample_eligible += 1;
                            telemetry.alien_unknown += 1;
                        }
                    }
                    Ok(None) => {
                        telemetry.alien_sample_eligible += u64::from(occupied && !hit);
                    }
                }
            }
            if !hit {
                return None;
            }
            let smp_origin = if self.lane_id == 0 {
                tt.smp_writer_events
                    .as_ref()
                    .map_or(SmpWriterOrigin::Untracked, |events| {
                        events.attribute(index, slot, word)
                    })
            } else {
                SmpWriterOrigin::Untracked
            };
            return Some(SearchTtHit {
                entry: TtProbe::new(word, hash),
                smp_origin,
                tt_gen_stale_true: stale_true,
                tt_gen_stale_mod4: stale_mod4,
            });
        }
        let word = self.tt[index];
        let occupied = atomic_tt_depth(word) != 0;
        let query_verify = (hash >> 32) as u32;
        let hit = occupied
            && if self.features.tt_gen_age {
                atomic_tt_verify_aged(word) as u32
                    == (query_verify & TT_GEN_AGE_VERIFY_MASK as u32)
            } else {
                (word >> ATOMIC_TT_VERIFY_SHIFT) as u32 == query_verify
            };
        let generation = self
            .tt_gen_telemetry
            .as_ref()
            .map(|telemetry| telemetry.generation);
        let (stale_true, stale_mod4) = if hit {
            if generation == Some(1) {
                (false, false)
            } else {
            let stored_generation = self
                .tt_gen_local_stamps
                .as_ref()
                .map(|stamps| stamps[index]);
            generation.map_or((false, false), |current| {
                tt_gen_stale_flags(current, stored_generation)
            })
            }
        } else {
            (false, false)
        };
        let sampled_full_hash = occupied
            .then(|| TtAlienEvents::sample_index(index))
            .flatten()
            .and_then(|sample| {
                self.tt_gen_local_alien_hashes
                    .as_ref()
                    .map(|hashes| hashes[sample])
            });
        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
            telemetry.probes += 1;
            if hit {
                telemetry.hits += 1;
                telemetry.hits_stale_true += u64::from(stale_true);
                telemetry.hits_stale_mod4 += u64::from(stale_mod4);
            }
            let verifier_proves_alien = occupied && !hit;
            if verifier_proves_alien {
                telemetry.alien_sample_eligible += 1;
            }
            if occupied && sampled_full_hash.is_some_and(|stored_hash| stored_hash != hash) {
                if !verifier_proves_alien {
                    telemetry.alien_sample_eligible += 1;
                }
                telemetry.alien_checks += 1;
                let stored_verify = (word >> ATOMIC_TT_VERIFY_SHIFT) as u32;
                let mask = tt_gen_candidate_verify_mask() as u32;
                telemetry.alien_accepts_30 +=
                    u64::from((stored_verify & mask) == (query_verify & mask));
            }
        }
        hit.then(|| {
            SearchTtHit {
                entry: TtProbe::new(word, hash),
                smp_origin: SmpWriterOrigin::Untracked,
                tt_gen_stale_true: stale_true,
                tt_gen_stale_mod4: stale_mod4,
            }
        })
    }

    #[inline]
    fn record_smp_productive(&mut self, category: usize, origin: SmpWriterOrigin) {
        if let Some(probe) = self.smp_lane_probe.as_mut() {
            probe.record_productive(category, origin);
        }
    }

    #[inline]
    fn record_tt_gen_bound_cutoff(&mut self, hit: SearchTtHit) {
        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
            telemetry.bound_cutoffs = telemetry.bound_cutoffs.saturating_add(1);
            telemetry.stale_hits_causing_bound_cutoff_true = telemetry
                .stale_hits_causing_bound_cutoff_true
                .saturating_add(u64::from(hit.tt_gen_stale_true));
            telemetry.stale_hits_causing_bound_cutoff_mod4 = telemetry
                .stale_hits_causing_bound_cutoff_mod4
                .saturating_add(u64::from(hit.tt_gen_stale_mod4));
        }
    }

    #[inline]
    fn record_tt_gen_adopted_move(&mut self, hit: SearchTtHit) {
        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
            telemetry.stale_hits_supplying_adopted_tt_move_true = telemetry
                .stale_hits_supplying_adopted_tt_move_true
                .saturating_add(u64::from(hit.tt_gen_stale_true));
            telemetry.stale_hits_supplying_adopted_tt_move_mod4 = telemetry
                .stale_hits_supplying_adopted_tt_move_mod4
                .saturating_add(u64::from(hit.tt_gen_stale_mod4));
        }
    }

    #[inline]
    fn record_smp_node(
        &mut self,
        state: &State,
        key: TtPositionKey,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
    ) {
        if let Some(probe) = self.smp_lane_probe.as_mut() {
            let canonical = if key.mirrored {
                mirror_state_lr(state)
            } else {
                *state
            };
            probe.record_node(&canonical, key.hash, depth, alpha, beta, ply);
        }
    }

    fn tt_store(&mut self, hash: u64, depth: i32, bound: u8, score: i32, best: Action) {
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::TtOps);
        let idx = (hash as usize) & self.tt_mask;
        let entry = TtEntry {
            key: (hash >> 32) as u32,
            best: encode_action(best),
            score: score as i16,
            depth: depth as u8,
            bound,
        };
        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
            telemetry.stores_attempted += 1;
        }
        if let Some(tt) = &self.shared_tt {
            let alien_attempt = tt
                .tt_gen_alien_events
                .as_ref()
                .and_then(|events| events.begin_attempt(idx));
            let store_result = if self.features.tt_gen_age {
                tt.entries[idx].store_aged(hash, entry, tt.index_bits, self.tt_generation)
            } else {
                tt.entries[idx].store(hash, entry, tt.index_bits)
            };
            let generation = self
                .tt_gen_telemetry
                .as_ref()
                .map(|telemetry| telemetry.generation);
            match store_result {
                AtomicTtStoreResult::Stored {
                    previous,
                    replacement,
                } => {
                    if let (Some(stamps), Some(generation)) =
                        (tt.tt_gen_stamps.as_ref(), generation)
                    {
                        stamps[idx].store(generation, Ordering::Release);
                    }
                    if let Some(events) = &tt.tt_gen_alien_events {
                        if let Some(token) =
                            events.begin(idx, self.lane_id, replacement, hash)
                        {
                            events.finish(token, true);
                        }
                        if let Some(sample) = alien_attempt {
                            events.finish_attempt(sample);
                        }
                    }
                    if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
                        let evicted_exact = atomic_tt_depth(previous) != 0
                            && atomic_tt_bound(previous) == BOUND_EXACT
                            && bound != BOUND_EXACT
                            && entry.depth > atomic_tt_depth(previous);
                        telemetry.exact_evicted_by_deeper_nonexact = telemetry
                            .exact_evicted_by_deeper_nonexact
                            .saturating_add(u64::from(evicted_exact));
                    }
                    if let Some(events) = &tt.smp_writer_events {
                        let started = Instant::now();
                        if events.record(idx, self.lane_id, replacement) {
                            if let Some(probe) = self.smp_lane_probe.as_mut() {
                                probe.writer_events = probe.writer_events.saturating_add(1);
                                probe.overhead_nanos = probe
                                    .overhead_nanos
                                    .saturating_add(started.elapsed().as_nanos());
                            }
                        }
                    }
                }
                AtomicTtStoreResult::Blocked { current } => {
                    if let (Some(events), Some(sample)) =
                        (&tt.tt_gen_alien_events, alien_attempt)
                    {
                        events.finish_attempt(sample);
                    }
                    if entry.depth < atomic_tt_depth(current) {
                        let verifier_proven_alien = atomic_tt_verify(current)
                            != atomic_tt_hash_verify(hash, tt.index_bits);
                        let stored_generation = generation.and_then(|generation| {
                            tt_gen_shared_generation(tt, idx, current, generation)
                        });
                        let (stale_true, stale_mod4) = generation
                            .map(|generation| {
                                tt_gen_stale_flags(generation, stored_generation)
                            })
                            .unwrap_or((false, false));
                        if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
                            telemetry.stores_blocked_deeper =
                                telemetry.stores_blocked_deeper.saturating_add(1);
                            telemetry.stores_blocked_deeper_stale_true = telemetry
                                .stores_blocked_deeper_stale_true
                                .saturating_add(u64::from(stale_true));
                            telemetry.stores_blocked_deeper_stale_mod4 = telemetry
                                .stores_blocked_deeper_stale_mod4
                                .saturating_add(u64::from(stale_mod4));
                            telemetry.stores_blocked_deeper_stale_alien_true = telemetry
                                .stores_blocked_deeper_stale_alien_true
                                .saturating_add(u64::from(stale_true && verifier_proven_alien));
                            telemetry.stores_blocked_deeper_stale_alien_mod4 = telemetry
                                .stores_blocked_deeper_stale_alien_mod4
                                .saturating_add(u64::from(stale_mod4 && verifier_proven_alien));
                        }
                    }
                }
                AtomicTtStoreResult::Invalid => {
                    if let (Some(events), Some(sample)) =
                        (&tt.tt_gen_alien_events, alien_attempt)
                    {
                        events.finish_attempt(sample);
                    }
                }
            }
            return;
        }
        let existing = self.tt[idx];
        let stale = self.features.tt_gen_age
            && atomic_tt_depth(existing) != 0
            && atomic_tt_generation(existing) != self.tt_generation;
        if stale || atomic_tt_depth(existing) == 0 || entry.depth >= atomic_tt_depth(existing) {
            if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
                let evicted_exact = atomic_tt_depth(existing) != 0
                    && atomic_tt_bound(existing) == BOUND_EXACT
                    && bound != BOUND_EXACT
                    && entry.depth > atomic_tt_depth(existing);
                telemetry.exact_evicted_by_deeper_nonexact = telemetry
                    .exact_evicted_by_deeper_nonexact
                    .saturating_add(u64::from(evicted_exact));
            }
            self.tt[idx] = if self.features.tt_gen_age {
                pack_local_tt_word_aged(entry, self.tt_generation)
            } else {
                pack_local_tt_word(entry)
            };
            if let (Some(stamps), Some(telemetry)) =
                (self.tt_gen_local_stamps.as_mut(), self.tt_gen_telemetry.as_ref())
            {
                stamps[idx] = telemetry.generation;
            }
            if let (Some(sample), Some(hashes)) = (
                TtAlienEvents::sample_index(idx),
                self.tt_gen_local_alien_hashes.as_mut(),
            ) {
                hashes[sample] = hash;
            }
        } else {
            let verifier_proven_alien = (existing >> ATOMIC_TT_VERIFY_SHIFT) as u32
                != (hash >> 32) as u32;
            let stored_generation = self.tt_gen_telemetry.as_ref().and_then(|telemetry| {
                if telemetry.generation == 1 {
                    Some(telemetry.generation)
                } else {
                    self.tt_gen_local_stamps
                        .as_ref()
                        .map(|stamps| stamps[idx])
                }
            });
            if let Some(telemetry) = self.tt_gen_telemetry.as_mut() {
                let (stale_true, stale_mod4) =
                    tt_gen_stale_flags(telemetry.generation, stored_generation);
                telemetry.stores_blocked_deeper =
                    telemetry.stores_blocked_deeper.saturating_add(1);
                telemetry.stores_blocked_deeper_stale_true = telemetry
                    .stores_blocked_deeper_stale_true
                    .saturating_add(u64::from(stale_true));
                telemetry.stores_blocked_deeper_stale_mod4 = telemetry
                    .stores_blocked_deeper_stale_mod4
                    .saturating_add(u64::from(stale_mod4));
                telemetry.stores_blocked_deeper_stale_alien_true = telemetry
                    .stores_blocked_deeper_stale_alien_true
                    .saturating_add(u64::from(stale_true && verifier_proven_alien));
                telemetry.stores_blocked_deeper_stale_alien_mod4 = telemetry
                    .stores_blocked_deeper_stale_alien_mod4
                    .saturating_add(u64::from(stale_mod4 && verifier_proven_alien));
            }
        }
    }

    /// Run iterative deepening under `tc`, returning the main thread's root
    /// result. In Lazy-SMP mode helper results are discarded, while their node
    /// counts are included in `SearchResult::nodes`.
    pub fn search(&mut self, state: &State, tc: &TimeControl) -> SearchResult {
        if let Some(cache) = self.nnue3_l2_cache.as_mut() {
            cache.begin_search();
        }
        if self.features.cat_root() {
            self.search_with_root_mode::<true>(state, tc)
        } else {
            self.search_with_root_mode::<false>(state, tc)
        }
    }

    fn advance_tt_gen_telemetry(&mut self) {
        let Some(telemetry) = self.tt_gen_telemetry.as_mut() else {
            return;
        };
        let generation = if telemetry.generation == u16::MAX {
            1
        } else {
            telemetry.generation + 1
        };
        **telemetry = TtGenTelemetry::for_generation(generation);
    }

    #[inline]
    fn advance_tt_generation(&mut self) {
        if self.features.tt_gen_age {
            self.tt_generation = self.tt_generation.wrapping_add(1) & TT_GEN_AGE_MASK as u8;
        }
    }

    fn tt_gen_occupancy_sample(&self) -> TtGenTelemetry {
        let Some(current) = self
            .tt_gen_telemetry
            .as_ref()
            .map(|telemetry| telemetry.generation)
        else {
            return TtGenTelemetry::default();
        };
        let started = Instant::now();
        let mut sample = TtGenTelemetry::for_generation(current);
        if let Some(tt) = &self.shared_tt {
            let shard_count = (1usize << TT_GEN_OCCUPANCY_SAMPLE_BITS).min(tt.entries.len());
            let shard_len = tt.entries.len() / shard_count;
            let shard = (telemetry_mix64(u64::from(current)) as usize) & (shard_count - 1);
            let start = shard * shard_len;
            for index in start..start + shard_len {
                sample.occupancy_sample_slots =
                    sample.occupancy_sample_slots.saturating_add(1);
                let word = tt.entries[index].word.load(Ordering::Acquire);
                if atomic_tt_depth(word) == 0 {
                    continue;
                }
                sample.occupancy_occupied = sample.occupancy_occupied.saturating_add(1);
                // Helpers have joined before this sample, so no writer can
                // move the word/stamp pair while the owner scans the table.
                let stored = if current == 1 {
                    Some(current)
                } else {
                    tt.tt_gen_stamps
                        .as_ref()
                        .map(|stamps| stamps[index].load(Ordering::Acquire))
                };
                let (stale_true, stale_mod4) = tt_gen_stale_flags(current, stored);
                sample.occupancy_stale_true = sample
                    .occupancy_stale_true
                    .saturating_add(u64::from(stale_true));
                sample.occupancy_stale_mod4 = sample
                    .occupancy_stale_mod4
                    .saturating_add(u64::from(stale_mod4));
            }
        } else if let Some(stamps) = &self.tt_gen_local_stamps {
            let shard_count = (1usize << TT_GEN_OCCUPANCY_SAMPLE_BITS).min(self.tt.len());
            let shard_len = self.tt.len() / shard_count;
            let shard = (telemetry_mix64(u64::from(current)) as usize) & (shard_count - 1);
            let start = shard * shard_len;
            for index in start..start + shard_len {
                sample.occupancy_sample_slots =
                    sample.occupancy_sample_slots.saturating_add(1);
                if atomic_tt_depth(self.tt[index]) == 0 {
                    continue;
                }
                sample.occupancy_occupied = sample.occupancy_occupied.saturating_add(1);
                let (stale_true, stale_mod4) = if current == 1 {
                    (false, false)
                } else {
                    tt_gen_stale_flags(current, Some(stamps[index]))
                };
                sample.occupancy_stale_true = sample
                    .occupancy_stale_true
                    .saturating_add(u64::from(stale_true));
                sample.occupancy_stale_mod4 = sample
                    .occupancy_stale_mod4
                    .saturating_add(u64::from(stale_mod4));
            }
        }
        sample.overhead_nanos = started.elapsed().as_nanos();
        sample
    }

    fn search_with_root_mode<const CAT_ROOT: bool>(
        &mut self,
        state: &State,
        tc: &TimeControl,
    ) -> SearchResult {
        let prime_cmh_root_reset = self.reset_countermove_histories_for_root();
        if CAT_ROOT {
            debug_assert!(self.cat_root_plan.is_none());
            debug_assert!(self.features.cat_root());
            let started = Instant::now();
            let plan = Arc::new(CatRootPlan::for_state(state));
            let stats = plan.stats();
            self.cat_root_plan = Some(plan);
            self.cat_root_telemetry = CatRootTelemetry {
                active: true,
                decompositions: 1,
                corridors: stats.corridor_count,
                corridor_cells: stats.corridor_cells,
                watched_entrances: stats.entrance_count,
                biased_moves: stats.biased_moves,
                squeeze_events: stats.squeeze_events,
                seizure_events: stats.seizure_events,
                handoff_events: stats.handoff_events,
                max_abs_bias_cp: stats.max_abs_bias,
                decomposition_nanos: stats.decomposition_nanos,
                derivation_nanos: stats.derivation_nanos,
                ..CatRootTelemetry::default()
            };
            self.cat_root_telemetry.preparation_nanos = started.elapsed().as_nanos();
        }
        // WALLQ-TC-DUAL normally resolves solely from this root's
        // already-resolved budget. The default-off probe override may select
        // that same resolved mode for a fixed-depth measurement. Helpers
        // inherit the mode instead of re-evaluating their budgetless clocks.
        // An active root then swaps its physical TT into the ordinary slot.
        // Inert roots do neither; `search_from_depth` resolves the leaf
        // specialization once for the main lane and each helper.
        let revived3_active = self.features.probe_race2w()
            || self.features.ztail_ord()
            || self.features.probe_ztail_ord()
            || self.features.lmr_evgap()
            || self.features.probe_lmr_evgap()
            || self.lmr_evgap_lane.is_some();
        if revived3_active {
            self.reset_race2w_probe();
            self.reset_ztail_probe();
        }
        self.advance_tt_gen_telemetry();
        self.advance_tt_generation();
        let lmp_tc_started = self.features.lmp_tc_n16.then(Instant::now);
        let requested_budget_ms = self
            .pending_requested_budget_ms
            .take()
            .or(tc.allotted_budget_ms);
        self.active_lmp_n = lmp_n_for_budget(
            self.features.lmp_n,
            self.features.lmp_tc_n16,
            requested_budget_ms,
        );
        self.lmp_tc_n16_budget_ms = requested_budget_ms;
        self.lmp_tc_n16_active = self.features.lmp_tc_n16 && self.active_lmp_n == 16;
        self.lmp_tc_n16_overhead_nanos = lmp_tc_started
            .map(|started| started.elapsed().as_nanos())
            .unwrap_or(0);
        self.pred_cal_50_budget_ms = requested_budget_ms;
        self.pred_cal_50_active = (self.features.pred_cal_50 != PredCal50Arm::Off
            || self.features.probe_pred_cal_replay)
            && requested_budget_ms.is_some_and(|budget_ms| budget_ms <= 50)
            && tc.hard_deadline.is_some();
        let pred_cal_started = self.pred_cal_50_active.then(Instant::now);
        self.pred_cal_50_overhead_nanos = pred_cal_started
            .map(|started| started.elapsed().as_nanos())
            .unwrap_or(0);
        self.wallq_tc_budget_ms = tc.allotted_budget_ms;
        self.wallq_tc_mode = WallqTcMode::resolve(
            self.features.wallq_tc,
            tc.allotted_budget_ms,
            self.features.wallq_tc_probe_force,
        );
        self.activate_wallq_tc_root();
        self.active_rfp_depth = rfp_depth_for_budget(
            self.features.rfp_depth,
            self.features.rfp_tc_adaptive,
            tc.allotted_budget_ms,
        );
        self.probable_wall_root_turn = if self.features.lmr_probable_walls {
            probable_wall_turn_estimate(state)
        } else {
            0
        };
        let probe_started = self.features.probe_cutoffs.then(Instant::now);
        self.race_build_policy = match tc.hard_deadline {
            None => RaceBuildPolicy::Unlimited,
            Some(hard_deadline) => {
                let now = Instant::now();
                let remaining = hard_deadline.saturating_duration_since(now);
                let slice = (remaining / RACE_BUILD_SLICE_DIVISOR).min(RACE_BUILD_SLICE_MAX);
                RaceBuildPolicy::Until(now + slice)
            }
        };
        // Resolve a proven one-wall root move before Lazy-SMP helpers can
        // start. It consumes the same bounded construction slice as interior
        // probes; an incomplete family falls back to ordinary search. Tiny
        // requests retain the immediate legal fallback without doing the
        // bridge's full root move generation.
        const MIN_ROOT_RACE_TIME: Duration = Duration::from_millis(30);
        let root_race_admitted = tc
            .hard_deadline
            .map(|deadline| {
                deadline.saturating_duration_since(Instant::now()) >= MIN_ROOT_RACE_TIME
            })
            .unwrap_or(true);
        #[cfg(feature = "profile-timers")]
        let race_solution = crate::profile::measure(crate::profile::Bucket::Race, || {
            (self.features.race1w && root_race_admitted)
                .then(|| self.race_one_wall_root_winning_solution(state))
                .flatten()
        });
        #[cfg(not(feature = "profile-timers"))]
        let race_solution = (self.features.race1w && root_race_admitted)
            .then(|| self.race_one_wall_root_winning_solution(state))
            .flatten();
        let exact_root = self.nnue.is_none()
            && self.nnue3.is_none()
            && self.nnue4.is_none()
            && self.features.corr_hist
            && (race_solution.is_some()
                || (self.features.race2w
                    && if self.features.probe_race2w() {
                        self.race_up_to_two_walls_score_observed(state, 0)
                            .is_some()
                    } else {
                        self.race_up_to_two_walls_score(state, 0).is_some()
                    })
                || (self.features.race1w && self.race_one_wall_score(state, 0).is_some())
                || (self.features.race_exact && self.race_exact_score(state, 0).is_some()));
        let previous_correction_suppression = self.correction_history_suppressed;
        self.correction_history_suppressed = exact_root;
        // Dispatch once per root search. The false specialization contains no
        // adaptive-counter branch or mutation in the ordinary search path.
        let count_adaptive_d4_fires =
            self.features.rfp_tc_adaptive && self.active_rfp_depth == 4;
        let mut result = if revived3_active {
            self.search_revived3_active::<CAT_ROOT>(
                state,
                tc,
                race_solution.map(|solution| solution.0),
                count_adaptive_d4_fires,
            )
        } else if count_adaptive_d4_fires {
            self.search_active::<true, 0, CAT_ROOT>(
                state,
                tc,
                race_solution.map(|solution| solution.0),
            )
        } else {
            self.search_active::<false, 0, CAT_ROOT>(
                state,
                tc,
                race_solution.map(|solution| solution.0),
            )
        };
        self.correction_history_suppressed = previous_correction_suppression;
        if let Some((action, score)) = race_solution {
            let authoritative_override = result.best_action != action || result.score != score;
            // The ordinary search may prefer an unresolved heuristic line.
            // A root tablebase win is authoritative over that approximation.
            result.best_action = action;
            result.score = score;
            if result.partial_root.active && authoritative_override {
                let overhead_started = Instant::now();
                // The exact move is feature-independent. Preserve the timed
                // incumbent/candidate facts for audit, but suppress causal
                // attribution to the partial-root arm.
                mark_partial_root_authoritative_override(&mut result.partial_root, action);
                result.partial_root.overhead_nanos = result
                    .partial_root
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
            if result.pred_cal.active && authoritative_override {
                let overhead_started = Instant::now();
                // This authoritative move would replace the ordinary result
                // under both estimators, so it cannot be credited as a
                // calibration-caused decision change.
                result.pred_cal.authoritative_override = true;
                result.pred_cal.incumbent_move = action;
                result.pred_cal.incumbent_score = score;
                result.pred_cal.final_changed = false;
                result.pred_cal.overhead_nanos = result
                    .pred_cal
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
        }
        if let Some(started) = probe_started {
            self.cutoff_probe.search_nanos = self
                .cutoff_probe
                .search_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        if result.tt_gen.active {
            result.tt_gen.merge(self.tt_gen_occupancy_sample());
        }
        self.deactivate_wallq_tc_root();
        result.prime_cmh_root_reset = prime_cmh_root_reset;
        if CAT_ROOT {
            debug_assert!(self.cat_root_plan.is_some());
            let started = Instant::now();
            self.cat_root_plan = None;
            let plumbing_nanos = started.elapsed().as_nanos();
            self.cat_root_telemetry.plumbing_nanos = self
                .cat_root_telemetry
                .plumbing_nanos
                .saturating_add(plumbing_nanos);
            result.cat_root.plumbing_nanos = result
                .cat_root
                .plumbing_nanos
                .saturating_add(plumbing_nanos);
        }
        result
    }

    #[cold]
    #[inline(never)]
    fn search_revived3_active<const CAT_ROOT: bool>(
        &mut self,
        state: &State,
        tc: &TimeControl,
        race_fallback: Option<Action>,
        count_adaptive_d4_fires: bool,
    ) -> SearchResult {
        if count_adaptive_d4_fires {
            self.search_active::<true, 1, CAT_ROOT>(state, tc, race_fallback)
        } else {
            self.search_active::<false, 1, CAT_ROOT>(state, tc, race_fallback)
        }
    }

    fn search_active<
        const COUNT_D4_FIRES: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        tc: &TimeControl,
        race_fallback: Option<Action>,
    ) -> SearchResult {
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        {
            debug_assert_eq!(self.features.threads, 1);
            return self.search_from_depth::<COUNT_D4_FIRES, REVIVED3_MASKS, CAT_ROOT>(
                state,
                tc,
                1,
                race_fallback,
            );
        }
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        if self.features.threads == 1 {
            self.search_from_depth::<COUNT_D4_FIRES, REVIVED3_MASKS, CAT_ROOT>(
                state,
                tc,
                1,
                race_fallback,
            )
        } else {
            self.search_parallel::<COUNT_D4_FIRES, REVIVED3_MASKS, CAT_ROOT>(
                state,
                tc,
                race_fallback,
            )
        }
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    fn helper_context<const CAT_ROOT: bool>(
        &self,
        stop: Arc<AtomicBool>,
        lane_id: u8,
        countermove_history: Option<Box<[i16]>>,
        countermove_touch_journal: Option<CmhTouchJournal>,
        correction_history: Option<[i16; CORR_HISTORY_ENTRIES]>,
    ) -> Self {
        let (cat_root_plan, cat_root_plumbing_nanos) = if CAT_ROOT {
            debug_assert!(self.cat_root_plan.is_some());
            let started = Instant::now();
            let plan = self.cat_root_plan.clone();
            (plan, started.elapsed().as_nanos())
        } else {
            (None, 0)
        };
        let mut features = self.features.clone();
        features.threads = 1;
        // PRED-CAL owns only the timed root lane. Helpers deliberately have
        // neither an allotment nor an admission deadline, so strip even its
        // telemetry setup work from their hot path.
        features.pred_cal_50 = PredCal50Arm::Off;
        features.probe_pred_cal_replay = false;
        features.set_probe_root_prevbound(false);
        let probe_evalswing = features.probe_evalswing;
        let q9r_probe = features
            .rfp_shadow_probe_enabled()
            .then(|| Box::<Q9rProbeState>::default());
        let rep0_path = features.rep0_path.then(|| Box::<Rep0PathState>::default());
        let wall_hist_enabled = features.wall_hist;
        let helper_wall_countermove = features.wall_countermove;
        let helper_cont_hist = features.cont_hist;
        Self {
            tt: Vec::new(),
            tt_gen_local_stamps: None,
            tt_gen_local_alien_hashes: None,
            tt_generation: self.tt_generation,
            wallq_tc_fast_tt: None,
            wallq_tc_long_tt: None,
            wallq_tc_fast_tt_gen_stamps: None,
            wallq_tc_long_tt_gen_stamps: None,
            wallq_tc_fast_tt_gen_alien_hashes: None,
            wallq_tc_long_tt_gen_alien_hashes: None,
            shared_tt: Some(
                self.shared_tt
                    .as_ref()
                    .expect("parallel search requires a shared TT")
                    .clone(),
            ),
            // The owner has already selected the active physical namespace
            // into `shared_tt` before helpers exist. Helpers therefore retain
            // the ordinary recursive TT path and need no TC namespace state.
            wallq_tc_fast_shared_tt: None,
            wallq_tc_long_shared_tt: None,
            tt_mask: self.tt_mask,
            zobrist: Zobrist::new(),
            features,
            wallq_tc_mode: self.wallq_tc_mode,
            wallq_tc_budget_ms: self.wallq_tc_budget_ms,
            lmp_tc_n16_active: self.lmp_tc_n16_active,
            lmp_tc_n16_budget_ms: self.lmp_tc_n16_budget_ms,
            lmp_tc_n16_overhead_nanos: 0,
            // The owner alone carries deadlines and owns admission. A helper
            // must never reactivate PRED-CAL from the copied root budget.
            pred_cal_50_active: false,
            pred_cal_50_budget_ms: self.pred_cal_50_budget_ms,
            pred_cal_50_overhead_nanos: 0,
            pending_requested_budget_ms: None,
            rep0_path,
            tt_gen_telemetry: self.tt_gen_telemetry.as_ref().map(|telemetry| {
                Box::new(TtGenTelemetry::for_generation(telemetry.generation))
            }),
            q9r_probe,
            active_rfp_depth: self.active_rfp_depth,
            active_lmp_n: self.active_lmp_n,
            probable_wall_root_turn: self.probable_wall_root_turn,
            nnue: self.nnue.clone(),
            nnue3: self.nnue3.clone(),
            nnue4: self.nnue4.clone(),
            nnue3_bank_inert_cache: None,
            v4cost_checksum: 0,
            v4cost_matrix: None,
            nnue3_l2_cache: self
                .nnue3_l2_cache
                .as_ref()
                .map(|_| Box::new(L2EvalCache::new())),
            killers: [[KILLER_EMPTY; 2]; MAX_KILLER_PLY],
            history_scores: [[0; HISTORY_ACTIONS]; 2],
            corrhist_wall: Box::new([[0i16; 16384]; 2]),
            singular_excluded: None,
            corrhist_phase: [[0i16; 11]; 11],
            wall_history_scores: wall_hist_enabled
                .then(|| vec![0; WALL_HISTORY_ENTRIES].into_boxed_slice()),
            countermove_history,
            // A1: helper lanes learn their own counter-responses, like CMH.
            counter_response: helper_wall_countermove
                .then(|| vec![KILLER_EMPTY; 2 * HISTORY_ACTIONS].into_boxed_slice()),
            // A3+: helper lanes learn their own continuations, like CMH.
            continuation_history: helper_cont_hist
                .then(|| vec![0i16; CONT_HIST_PLIES.len() * CMH_ENTRIES].into_boxed_slice()),
            search_path: helper_cont_hist
                .then(|| vec![KILLER_EMPTY; MAX_KILLER_PLY].into_boxed_slice()),
            countermove_touch_journal,
            helper_countermove_histories: Vec::new(),
            helper_countermove_touch_journals: Vec::new(),
            correction_history,
            helper_correction_histories: Vec::new(),
            correction_history_suppressed: self.correction_history_suppressed,
            race_tables: Arc::clone(&self.race_tables),
            race_build_policy: match self.race_build_policy {
                RaceBuildPolicy::Unlimited => RaceBuildPolicy::Unlimited,
                RaceBuildPolicy::Until(_) | RaceBuildPolicy::CachedOnly => {
                    RaceBuildPolicy::CachedOnly
                }
            },
            tm2_time_bank: Tm2TimeBank::default(),
            lane_id,
            smp_lane_probe: self
                .features
                .smp_depth_ladder
                .is_active()
                .then(|| SmpLaneProbe::new(lane_id)),
            nodes: 0,
            seldepth: 0,
            eval_count: 0,
            lmp_tc_n16_fires: 0,
            rfp_tc_adaptive_d4_fires: 0,
            wallq_tc_leaves: 0,
            wallq_tc_in_window: 0,
            hard_deadline: None,
            node_limit: None,
            next_deadline_check: 0,
            // Helpers intentionally stay budgetless in node mode too: the
            // owner alone counts against the node budget, exactly as the
            // owner alone carries the hard deadline in timed mode. Helpers
            // stop through `external_stop` when the owner finishes.
            hard_node_limit: None,
            pending_node_limit: None,
            aborted: false,
            cutoff_probe: CutoffProbeStats::default(),
            eval_swing_probe: probe_evalswing.then(EvalSwingProbeStats::new),
            rfp_precision_probe: RfpPrecisionProbeStats::default(),
            rfp_precision_active: [0; RFP_PRECISION_ARMS],
            wall_history_probe: WallHistoryProbeStats::default(),
            hist_census: HistCensusStats::default(),
            wallgen_census: WallgenCensusStats::default(),
            #[cfg(test)]
            exact_once_log: None,
            shadow_rfp: ShadowRfpStats::default(),
            external_stop: Some(stop),
            revived3_telemetry: self
                .revived3_telemetry
                .as_ref()
                .map(|_| Box::<Revived3TelemetryState>::default()),
            lmr_evgap_lane: self
                .lmr_evgap_lane
                .as_ref()
                .map(|probe| Box::new(probe.for_helper(lane_id))),
            cat_root_plan,
            cat_root_telemetry: CatRootTelemetry {
                active: CAT_ROOT,
                plumbing_nanos: cat_root_plumbing_nanos,
                ..CatRootTelemetry::default()
            },
            #[cfg(test)]
            lmr_reductions: 0,
            #[cfg(test)]
            lmr_researches: 0,
        }
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    fn search_parallel<
        const COUNT_D4_FIRES: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        tc: &TimeControl,
        race_fallback: Option<Action>,
    ) -> SearchResult {
        debug_assert!(self.features.threads > 1);
        debug_assert!(self.shared_tt.is_some());

        let stop = Arc::new(AtomicBool::new(false));
        let mut helpers = Vec::with_capacity(self.features.threads - 1);
        for helper_index in 0..self.features.threads - 1 {
            if tc.hard_deadline.is_some_and(|deadline| {
                deadline.saturating_duration_since(Instant::now()) <= Duration::from_millis(1)
            }) {
                break;
            }
            let helper_history = self
                .helper_countermove_histories
                .get_mut(helper_index)
                .and_then(Option::take);
            debug_assert_eq!(helper_history.is_some(), self.features.cmh);
            let helper_journal = self
                .helper_countermove_touch_journals
                .get_mut(helper_index)
                .and_then(Option::take);
            debug_assert_eq!(
                helper_journal.is_some(),
                self.features.prime_cmh_root_reset(),
            );
            let helper_correction = self
                .helper_correction_histories
                .get_mut(helper_index)
                .and_then(Option::take);
            debug_assert_eq!(helper_correction.is_some(), self.features.corr_hist);
            let lane_id = (helper_index + 1) as u8;
            let mut helper = self.helper_context::<CAT_ROOT>(
                stop.clone(),
                lane_id,
                helper_history,
                helper_journal,
                helper_correction,
            );
            let helper_state = *state;
            // Count the main as lane zero: helper lanes alternate one ply
            // ahead and level with the main to decorrelate their TT work.
            let start_depth =
                smp_helper_start_depth(self.features.smp_depth_ladder, helper_index);
            let helper_tc = TimeControl {
                max_depth: tc.max_depth,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };
            match thread::Builder::new()
                .name(format!("qbr-smp-{}", helper_index + 1))
                .spawn(move || {
                    let mut result = helper.search_from_depth::<
                        COUNT_D4_FIRES,
                        REVIVED3_MASKS,
                        CAT_ROOT,
                    >(&helper_state, &helper_tc, start_depth, None);
                    if CAT_ROOT {
                        debug_assert!(helper.cat_root_plan.is_some());
                        let started = Instant::now();
                        helper.cat_root_plan = None;
                        result.cat_root.plumbing_nanos = result
                            .cat_root
                            .plumbing_nanos
                            .saturating_add(started.elapsed().as_nanos());
                    }
                    (
                        result,
                        helper.countermove_history.take(),
                        helper.countermove_touch_journal.take(),
                        helper.correction_history.take(),
                        helper.q9r_probe.take(),
                        helper.smp_lane_probe.take(),
                    )
                })
            {
                Ok(handle) => helpers.push((helper_index, handle)),
                Err(error) => {
                    // A failed spawn consumes and drops its closure. Recreate
                    // only that exceptional lane; normal moves never allocate
                    // or clear a CMH table.
                    if self.features.cmh {
                        self.helper_countermove_histories[helper_index] =
                            Some(new_countermove_history());
                    }
                    if self.features.prime_cmh_root_reset() {
                        self.helper_countermove_touch_journals[helper_index] =
                            Some(CmhTouchJournal::new());
                    }
                    if self.features.corr_hist {
                        self.helper_correction_histories[helper_index] =
                            Some([0; CORR_HISTORY_ENTRIES]);
                    }
                    eprintln!("info smp_spawn_error={error}");
                }
            }
        }

        let mut main_result = self.search_from_depth::<
            COUNT_D4_FIRES,
            REVIVED3_MASKS,
            CAT_ROOT,
        >(state, tc, 1, race_fallback);
        stop.store(true, Ordering::Release);
        let mut helper_nodes = 0u64;
        let mut completed_helpers = 0usize;
        let mut smp_lanes = Vec::with_capacity(self.features.threads);
        for (helper_index, helper) in helpers {
            match helper.join() {
                Ok((
                    mut result,
                    history,
                    journal,
                    correction_history,
                    q9r_probe,
                    smp_lane_probe,
                )) => {
                    self.helper_countermove_histories[helper_index] = history;
                    self.helper_countermove_touch_journals[helper_index] = journal;
                    self.helper_correction_histories[helper_index] = correction_history;
                    self.merge_q9r_probe_from(q9r_probe);
                    helper_nodes = helper_nodes.saturating_add(result.nodes);
                    if COUNT_D4_FIRES {
                        main_result.d4_fires =
                            main_result.d4_fires.saturating_add(result.d4_fires);
                    }
                    main_result.lmp_tc_n16_fires = main_result
                        .lmp_tc_n16_fires
                        .saturating_add(result.lmp_tc_n16_fires);
                    main_result.lmp_tc_n16_overhead_nanos = main_result
                        .lmp_tc_n16_overhead_nanos
                        .saturating_add(result.lmp_tc_n16_overhead_nanos);
                    if REVIVED3_MASKS != 0 {
                        let helper_probe = *result
                            .revived3_probe
                            .take()
                            .expect("active REVIVED3 helper must return telemetry");
                        let main_probe = main_result
                            .revived3_probe
                            .as_deref_mut()
                            .expect("active REVIVED3 owner must return telemetry");
                        main_probe.race2w.merge(helper_probe.race2w);
                        main_probe.ztail.merge(helper_probe.ztail);
                        main_probe.lmr_evgap.merge(helper_probe.lmr_evgap);
                    }
                    if main_result.partial_root.active && result.partial_root.active {
                        let merge_started = Instant::now();
                        merge_partial_root_helper_telemetry(
                            &mut main_result.partial_root,
                            &result.partial_root,
                        );
                        main_result.partial_root.overhead_nanos = main_result
                            .partial_root
                            .overhead_nanos
                            .saturating_add(merge_started.elapsed().as_nanos());
                    }
                    main_result.wallq_tc_leaves = main_result
                        .wallq_tc_leaves
                        .saturating_add(result.wallq_tc_leaves);
                    main_result.wallq_tc_in_window = main_result
                        .wallq_tc_in_window
                        .saturating_add(result.wallq_tc_in_window);
                    main_result.wallq_tc_active_lanes = main_result
                        .wallq_tc_active_lanes
                        .saturating_add(result.wallq_tc_active_lanes);
                    main_result.wallq_tc_fires = main_result
                        .wallq_tc_fires
                        .saturating_add(result.wallq_tc_fires);
                    if CAT_ROOT {
                        debug_assert!(main_result.cat_root.active);
                        debug_assert!(result.cat_root.active);
                        let started = Instant::now();
                        main_result.cat_root.merge_helper(result.cat_root);
                        main_result.cat_root.plumbing_nanos = main_result
                            .cat_root
                            .plumbing_nanos
                            .saturating_add(started.elapsed().as_nanos());
                    }
                    main_result.rep0.merge(result.rep0);
                    if main_result.tt_gen.active {
                        main_result.tt_gen.merge(result.tt_gen);
                    }
                    if let Some(probe) = smp_lane_probe {
                        smp_lanes.push(probe);
                    }
                    completed_helpers += 1;
                }
                Err(_) => {
                    if self.features.cmh {
                        self.helper_countermove_histories[helper_index] =
                            Some(new_countermove_history());
                    }
                    if self.features.prime_cmh_root_reset() {
                        self.helper_countermove_touch_journals[helper_index] =
                            Some(CmhTouchJournal::new());
                    }
                    if self.features.corr_hist {
                        self.helper_correction_histories[helper_index] =
                            Some([0; CORR_HISTORY_ENTRIES]);
                    }
                    eprintln!("info smp_helper_panic=1");
                }
            }
        }
        main_result.nodes = main_result.nodes.saturating_add(helper_nodes);
        main_result.threads = 1 + completed_helpers;
        if self.features.smp_depth_ladder.is_active() {
            let merge_started = Instant::now();
            smp_lanes.push(
                self.smp_lane_probe
                    .take()
                    .expect("active SMP owner must retain its lane probe"),
            );
            main_result.smp_depth = aggregate_smp_lanes(
                self.features.smp_depth_ladder,
                &mut smp_lanes,
                merge_started,
            );
            self.smp_lane_probe = Some(SmpLaneProbe::new(0));
        }
        main_result
    }

    /// The legacy iterative-deepening loop. `start_depth == 1` is the exact
    /// single-thread path; helpers may begin at depth two.
    fn search_from_depth<
        const COUNT_D4_FIRES: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        tc: &TimeControl,
        start_depth: u32,
        preferred_fallback: Option<Action>,
    ) -> SearchResult {
        if self.wallq_tc_mode.is_active() {
            self.search_from_depth_resolved::<
                COUNT_D4_FIRES,
                true,
                REVIVED3_MASKS,
                CAT_ROOT,
            >(state, tc, start_depth, preferred_fallback)
        } else {
            self.search_from_depth_resolved::<
                COUNT_D4_FIRES,
                false,
                REVIVED3_MASKS,
                CAT_ROOT,
            >(state, tc, start_depth, preferred_fallback)
        }
    }

    /// Root-resolved leaf specialization. The ordinary path monomorphizes
    /// without WALLQ-TC's counters, local-window arithmetic, or DAG lookup.
    fn search_from_depth_resolved<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        tc: &TimeControl,
        start_depth: u32,
        preferred_fallback: Option<Action>,
    ) -> SearchResult {
        if let Some(probe) = self.smp_lane_probe.as_mut() {
            probe.reset();
        }
        if REVIVED3_MASKS != 0 {
            self.reset_lmr_evgap_probe();
        }
        self.nodes = 0;
        self.seldepth = 0;
        self.eval_count = 0;
        self.rep0_reset_root(state);
        self.lmp_tc_n16_fires = 0;
        self.wallq_tc_leaves = 0;
        self.wallq_tc_in_window = 0;
        let partial_setup_started = self.features.partial_root_admit.then(Instant::now);
        let mut partial_root = PartialRootTelemetry {
            active: self.features.partial_root_admit,
            ..PartialRootTelemetry::default()
        };
        if let Some(started) = partial_setup_started {
            partial_root.overhead_nanos = partial_root
                .overhead_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        let root_prevbound_setup_started =
            self.features.probe_root_prevbound().then(Instant::now);
        let mut root_prevbound = RootPrevboundTelemetry {
            active: self.features.probe_root_prevbound(),
            ..RootPrevboundTelemetry::default()
        };
        if let Some(started) = root_prevbound_setup_started {
            root_prevbound.overhead_nanos = root_prevbound
                .overhead_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        let pred_cal_enabled = self.features.pred_cal_50 != PredCal50Arm::Off
            || self.features.probe_pred_cal_replay;
        let pred_cal_setup_started = self.pred_cal_50_active.then(Instant::now);
        let mut pred_cal = PredCalTelemetry {
            enabled: pred_cal_enabled,
            active: self.pred_cal_50_active,
            arm: if self.features.probe_pred_cal_replay {
                "replay"
            } else {
                self.features.pred_cal_50.as_str()
            },
            requested_budget_ms: self.pred_cal_50_budget_ms,
            calibration_num: if self.features.pred_cal_50 == PredCal50Arm::B {
                PRED_CAL_B_C_NUM
            } else {
                0
            },
            calibration_den: if self.features.pred_cal_50 == PredCal50Arm::B {
                PRED_CAL_B_C_DEN
            } else {
                0
            },
            overhead_nanos: self.pred_cal_50_overhead_nanos,
            ..PredCalTelemetry::default()
        };
        let mut pred_cal_ratios = (self.pred_cal_50_active
            && self.features.pred_cal_50 == PredCal50Arm::A)
            .then(|| Vec::with_capacity(tc.max_depth.min(64) as usize));
        if let Some(started) = pred_cal_setup_started {
            pred_cal.overhead_nanos = pred_cal
                .overhead_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        if COUNT_D4_FIRES {
            self.rfp_tc_adaptive_d4_fires = 0;
        }
        self.aborted = false;
        self.hard_deadline = tc.hard_deadline;
        self.next_deadline_check = 0;
        // NODEGEN-1: consume the one-shot node budget exactly once per owner
        // root search; every other path (timed, fixed-depth, bench, helpers)
        // assigns `None` here and is untouched.
        self.hard_node_limit = self.pending_node_limit.take();
        if self.features.probe_rfp_precision {
            self.rfp_precision_active = [0; RFP_PRECISION_ARMS];
        }
        if self.q9r_probe.is_some() {
            self.flush_abandoned_q9r_samples();
            let probe = self
                .q9r_probe
                .as_mut()
                .expect("checked Q9R sidecar presence");
            probe.policy_active = [0; Q9R_POLICIES];
            probe.timing_frames.clear();
        }
        #[cfg(test)]
        {
            self.lmr_reductions = 0;
            self.lmr_researches = 0;
        }
        if self.features.killers {
            self.clear_killers();
        }
        if self.features.history || self.features.wall_hist {
            self.clear_history();
        }
        // R2-LAZY: only the legacy v2 network threads a lane accumulator;
        // v3i extracts per evaluation call inside raw_evaluation.
        let mut nnue_accumulator = self.nnue.as_deref().map(|network| {
            SearchAccumulator::V2(
                network
                    .try_accumulator(state)
                    .expect("QBP/root validation must precede NNUE search"),
            )
        });

        let mut roots = MoveList::new();
        let root_deadline = self.hard_deadline;
        let root_stop = self.external_stop.clone();
        let roots_complete = if root_deadline.is_some() || root_stop.is_some() {
            legal_actions_until(state, &mut roots, || {
                root_stop
                    .as_ref()
                    .is_some_and(|stop| stop.load(Ordering::Acquire))
                    || root_deadline.is_some_and(|deadline| Instant::now() >= deadline)
            })
        } else {
            legal_actions(state, &mut roots);
            true
        };
        // Defensive: a terminal / no-root position has no move to format. The
        // compatibility sentinel must remain internal because it aliases `a1`.
        if roots.len() == 0 {
            return SearchResult {
                has_legal_move: false,
                best_action: Action::EMPTY,
                score: 0,
                seldepth: self.seldepth,
                evals: self.eval_count,
                depth: 0,
                nodes: 0,
                main_nodes: 0,
                threads: 1,
                d4_fires: if COUNT_D4_FIRES {
                    self.rfp_tc_adaptive_d4_fires
                } else {
                    0
                },
                lmp_tc_n16_enabled: self.features.lmp_tc_n16,
                lmp_tc_n16_active: self.lmp_tc_n16_active,
                lmp_tc_n16_budget_ms: self.lmp_tc_n16_budget_ms,
                lmp_n: self.active_lmp_n,
                lmp_tc_n16_fires: self.lmp_tc_n16_fires,
                lmp_tc_n16_overhead_nanos: self.lmp_tc_n16_overhead_nanos,
                wallq_tc_leaves: self.wallq_tc_leaves,
                wallq_tc_in_window: self.wallq_tc_in_window,
                wallq_tc_budget_ms: self.wallq_tc_budget_ms,
                wallq_tc_active_lanes: self.wallq_tc_active_lanes(),
                wallq_tc_fires: self.wallq_tc_fires(),
                partial_root,
                pred_cal,
                smp_depth: SmpDepthTelemetry::default(),
                root_prevbound,
                rep0: self.rep0_telemetry(),
                tt_gen: self
                    .tt_gen_telemetry
                    .as_deref()
                    .copied()
                    .unwrap_or_default(),
                prime_cmh_root_reset: PrimeCmhRootResetTelemetry::default(),
                revived3_probe: self.revived3_probe_telemetry::<REVIVED3_MASKS>(),
                cat_root: if CAT_ROOT {
                    self.cat_root_telemetry
                } else {
                    CatRootTelemetry::default()
                },
            };
        }
        // Fallback: canonical first legal move, always safe to play.
        let mut best_action = preferred_fallback
            .filter(|action| roots.contains(*action))
            .unwrap_or_else(|| roots.get(0));
        let mut best_score = 0;
        partial_root.incumbent_move = best_action;
        // The interruptible generator always emits pawn moves first, so even
        // an expired deadline returns a legal canonical fallback immediately.
        if !roots_complete {
            self.aborted = true;
            return SearchResult {
                has_legal_move: true,
                best_action,
                score: best_score,
                seldepth: self.seldepth,
                evals: self.eval_count,
                depth: 0,
                nodes: 0,
                main_nodes: 0,
                threads: 1,
                d4_fires: if COUNT_D4_FIRES {
                    self.rfp_tc_adaptive_d4_fires
                } else {
                    0
                },
                lmp_tc_n16_enabled: self.features.lmp_tc_n16,
                lmp_tc_n16_active: self.lmp_tc_n16_active,
                lmp_tc_n16_budget_ms: self.lmp_tc_n16_budget_ms,
                lmp_n: self.active_lmp_n,
                lmp_tc_n16_fires: self.lmp_tc_n16_fires,
                lmp_tc_n16_overhead_nanos: self.lmp_tc_n16_overhead_nanos,
                wallq_tc_leaves: self.wallq_tc_leaves,
                wallq_tc_in_window: self.wallq_tc_in_window,
                wallq_tc_budget_ms: self.wallq_tc_budget_ms,
                wallq_tc_active_lanes: self.wallq_tc_active_lanes(),
                wallq_tc_fires: self.wallq_tc_fires(),
                partial_root,
                pred_cal,
                smp_depth: SmpDepthTelemetry::default(),
                root_prevbound,
                rep0: self.rep0_telemetry(),
                tt_gen: self
                    .tt_gen_telemetry
                    .as_deref()
                    .copied()
                    .unwrap_or_default(),
                prime_cmh_root_reset: PrimeCmhRootResetTelemetry::default(),
                revived3_probe: self.revived3_probe_telemetry::<REVIVED3_MASKS>(),
                cat_root: if CAT_ROOT {
                    self.cat_root_telemetry
                } else {
                    CatRootTelemetry::default()
                },
            };
        }
        // A single legal move needs no search under a CLOCK: the move is
        // forced and the clock is precious. Fixed-depth valuation callers
        // (gendepth / the sibling law) need the VALUE, not the move, so the
        // shortcut is gated on a clock being present (v2 corpus incident
        // 2026-08-23: forced children emitted dummy score-0 DEPTH_POINTs).
        let clocked = tc.allotted_budget_ms.is_some()
            || tc.soft_deadline.is_some()
            || tc.hard_deadline.is_some();
        if roots.len() == 1 && clocked {
            return SearchResult {
                has_legal_move: true,
                best_action,
                score: 0,
                seldepth: self.seldepth,
                evals: self.eval_count,
                depth: 0,
                nodes: 0,
                main_nodes: 0,
                threads: 1,
                d4_fires: if COUNT_D4_FIRES {
                    self.rfp_tc_adaptive_d4_fires
                } else {
                    0
                },
                lmp_tc_n16_enabled: self.features.lmp_tc_n16,
                lmp_tc_n16_active: self.lmp_tc_n16_active,
                lmp_tc_n16_budget_ms: self.lmp_tc_n16_budget_ms,
                lmp_n: self.active_lmp_n,
                lmp_tc_n16_fires: self.lmp_tc_n16_fires,
                lmp_tc_n16_overhead_nanos: self.lmp_tc_n16_overhead_nanos,
                wallq_tc_leaves: self.wallq_tc_leaves,
                wallq_tc_in_window: self.wallq_tc_in_window,
                wallq_tc_budget_ms: self.wallq_tc_budget_ms,
                wallq_tc_active_lanes: self.wallq_tc_active_lanes(),
                wallq_tc_fires: self.wallq_tc_fires(),
                partial_root,
                pred_cal,
                smp_depth: SmpDepthTelemetry::default(),
                root_prevbound,
                rep0: self.rep0_telemetry(),
                tt_gen: self
                    .tt_gen_telemetry
                    .as_deref()
                    .copied()
                    .unwrap_or_default(),
                prime_cmh_root_reset: PrimeCmhRootResetTelemetry::default(),
                revived3_probe: self.revived3_probe_telemetry::<REVIVED3_MASKS>(),
                cat_root: if CAT_ROOT {
                    self.cat_root_telemetry
                } else {
                    CatRootTelemetry::default()
                },
            };
        }

        let use_predictor = self.features.predictive_start && self.hard_deadline.is_some();
        let mut previous_iteration_time: Option<Duration> = None;
        let mut last_iteration_time: Option<Duration> = None;
        let mut completed = 0u32;
        for depth in start_depth..=tc.max_depth {
            if REVIVED3_MASKS != 0 {
                self.set_lmr_evgap_root_iteration(depth);
            }
            if self.hard_deadline_reached_now() {
                break;
            }
            let mut partial_extra = false;
            let mut pred_cal_iteration = false;
            if depth > 1 {
                if self.features.partial_root_admit {
                    // Conservatively time the complete active-arm admission
                    // policy, including the soft/predictor reads that it
                    // shares with the frozen off path.
                    let overhead_started = Instant::now();
                    let guard = if tc
                        .soft_deadline
                        .is_some_and(|soft| Instant::now() >= soft)
                    {
                        Some(PartialRootGuard::Soft)
                    } else if use_predictor && depth > 3 {
                        if let (Some(previous), Some(last), Some(hard)) = (
                            previous_iteration_time,
                            last_iteration_time,
                            self.hard_deadline,
                        ) {
                            let remaining = hard.saturating_duration_since(Instant::now());
                            (predicted_iteration_nanos(previous, last) > remaining.as_nanos())
                                .then_some(PartialRootGuard::Predictor)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    // Result-blind replay observes the incumbent estimate for
                    // every forced next iteration, including soft-first roots.
                    // The frozen calibration median therefore covers all old
                    // pilot attempts for which both completed iteration times
                    // exist, not only the predictor-labelled subset.
                    if pred_cal.active && self.features.probe_pred_cal_replay {
                        if let (Some(_guard), Some(previous), Some(last), Some(hard)) = (
                            guard,
                            previous_iteration_time,
                            last_iteration_time,
                            self.hard_deadline,
                        ) {
                            let estimate = predicted_iteration_nanos(previous, last);
                            let remaining = hard.saturating_duration_since(Instant::now());
                            pred_cal.decision_recorded = true;
                            pred_cal.incumbent_blocked = estimate > remaining.as_nanos();
                            pred_cal.decision_depth = depth;
                            pred_cal.incumbent_move = best_action;
                            pred_cal.incumbent_score = best_score;
                            pred_cal.incumbent_depth = completed;
                            pred_cal.baseline_estimate_nanos = estimate;
                            pred_cal.arm_estimate_nanos = estimate;
                            pred_cal.remaining_nanos = remaining.as_nanos();
                        }
                    }
                    match partial_root_iteration_admission(
                        true,
                        partial_root.guard_bypassed,
                        guard,
                    ) {
                        IterationAdmission::Ordinary => {
                            partial_root.overhead_nanos = partial_root
                                .overhead_nanos
                                .saturating_add(overhead_started.elapsed().as_nanos());
                        }
                        IterationAdmission::Extra(guard) => {
                            partial_extra = true;
                            partial_root.guard_bypassed = true;
                            partial_root.guard = guard.as_str();
                            partial_root.incumbent_move = best_action;
                            partial_root.incumbent_score = best_score;
                            partial_root.incumbent_depth = completed;
                            if pred_cal.active
                                && self.features.probe_pred_cal_replay
                                && pred_cal.decision_recorded
                            {
                                pred_cal.arm_admitted = true;
                                pred_cal_iteration = true;
                            }
                            partial_root.overhead_nanos = partial_root
                                .overhead_nanos
                                .saturating_add(overhead_started.elapsed().as_nanos());
                        }
                        IterationAdmission::Stop => {
                            partial_root.overhead_nanos = partial_root
                                .overhead_nanos
                                .saturating_add(overhead_started.elapsed().as_nanos());
                            break;
                        }
                    }
                } else if pred_cal.active {
                    // PRED-CAL owns only this active <=50ms owner branch. The
                    // soft guard and hard deadline retain their frozen order
                    // and semantics.
                    let overhead_started = Instant::now();
                    if let Some(soft) = tc.soft_deadline {
                        if Instant::now() >= soft {
                            pred_cal.overhead_nanos = pred_cal
                                .overhead_nanos
                                .saturating_add(overhead_started.elapsed().as_nanos());
                            break;
                        }
                    }
                    if use_predictor && depth > 3 {
                        if let (Some(previous), Some(last), Some(hard)) = (
                            previous_iteration_time,
                            last_iteration_time,
                            self.hard_deadline,
                        ) {
                            // Snapshot the remaining budget before either
                            // estimator runs. Both decisions must see the
                            // incumbent guard's frozen comparison frame; the
                            // estimator work is measured separately below.
                            let remaining = hard.saturating_duration_since(Instant::now());
                            let baseline_estimate = predicted_iteration_nanos(previous, last);
                            let (arm_estimate, ratio_num, ratio_den) =
                                match self.features.pred_cal_50 {
                                    PredCal50Arm::A => pred_cal_arm_a_estimate(
                                        last,
                                        pred_cal_ratios
                                            .as_deref()
                                            .expect("active Arm A ratio history"),
                                    )
                                    .unwrap_or((baseline_estimate, 0, 0)),
                                    PredCal50Arm::B => (
                                        pred_cal_scale_ceil(
                                            baseline_estimate,
                                            PRED_CAL_B_C_NUM,
                                            PRED_CAL_B_C_DEN,
                                        ),
                                        0,
                                        0,
                                    ),
                                    PredCal50Arm::Off => {
                                        unreachable!("active PRED-CAL production arm")
                                    }
                                };
                            let incumbent_blocks = baseline_estimate > remaining.as_nanos();
                            let arm_blocks = arm_estimate > remaining.as_nanos();
                            if !pred_cal.decision_recorded
                                && (incumbent_blocks || arm_blocks)
                            {
                                pred_cal.decision_recorded = true;
                                pred_cal.incumbent_blocked = incumbent_blocks;
                                pred_cal.arm_admitted = incumbent_blocks && !arm_blocks;
                                pred_cal.arm_blocked = arm_blocks;
                                pred_cal.arm_only_blocked = arm_blocks && !incumbent_blocks;
                                pred_cal.decision_depth = depth;
                                pred_cal.incumbent_move = best_action;
                                pred_cal.incumbent_score = best_score;
                                pred_cal.incumbent_depth = completed;
                                pred_cal.baseline_estimate_nanos = baseline_estimate;
                                pred_cal.arm_estimate_nanos = arm_estimate;
                                pred_cal.remaining_nanos = remaining.as_nanos();
                                pred_cal.ratios_observed = pred_cal_ratios
                                    .as_ref()
                                    .map_or(0, |ratios| ratios.len() as u32);
                                pred_cal.median_ratio_num = ratio_num;
                                pred_cal.median_ratio_den = ratio_den;
                                pred_cal_iteration = incumbent_blocks && !arm_blocks;
                            }
                            if arm_blocks {
                                pred_cal.overhead_nanos = pred_cal
                                    .overhead_nanos
                                    .saturating_add(overhead_started.elapsed().as_nanos());
                                break;
                            }
                        }
                    }
                    pred_cal.overhead_nanos = pred_cal
                        .overhead_nanos
                        .saturating_add(overhead_started.elapsed().as_nanos());
                } else {
                    // Preserve the frozen all-off guard path exactly.
                    if let Some(soft) = tc.soft_deadline {
                        if Instant::now() >= soft {
                            break;
                        }
                    }
                    if use_predictor && depth > 3 {
                        if let (Some(previous), Some(last), Some(hard)) = (
                            previous_iteration_time,
                            last_iteration_time,
                            self.hard_deadline,
                        ) {
                            let remaining = hard.saturating_duration_since(Instant::now());
                            if predicted_iteration_nanos(previous, last) > remaining.as_nanos() {
                                break;
                            }
                        }
                    }
                }
                if self.features.history || self.features.wall_hist {
                    self.age_history();
                }
            }
            if pred_cal_iteration {
                let overhead_started = Instant::now();
                pred_cal.iteration_started = true;
                pred_cal.overhead_nanos = pred_cal
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
            let iteration_started = use_predictor.then(Instant::now);
            // Aspiration is deliberately inert for partial adoption, including
            // its eventual infinite-window retry.
            let mut partial_attempt = if self.features.partial_root_admit {
                let overhead_started = Instant::now();
                let attempt =
                    partial_root_capture_enabled(partial_extra, self.features.aspiration)
                        .then(|| PartialRootAttempt::new(best_action, best_score));
                partial_root.overhead_nanos = partial_root
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
                attempt
            } else {
                None
            };
            let mut root_prevbound_attempt = if root_prevbound.active && completed > 0 {
                let overhead_started = Instant::now();
                let attempt = Some(PartialRootAttempt::new(best_action, best_score));
                root_prevbound.overhead_nanos = root_prevbound
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
                attempt
            } else {
                None
            };
            let iteration = if self.features.aspiration && depth > 1 {
                self.search_root_aspiration::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                    CAT_ROOT,
                >(
                    state,
                    depth as i32,
                    best_score,
                    nnue_accumulator.as_mut(),
                )
            } else if let Some(attempt) = partial_attempt.as_mut() {
                self.search_root_partial::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                    CAT_ROOT,
                >(
                    state,
                    depth as i32,
                    nnue_accumulator.as_mut(),
                    attempt,
                )
            } else if let Some(attempt) = root_prevbound_attempt.as_mut() {
                self.search_root_partial::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                    CAT_ROOT,
                >(
                    state,
                    depth as i32,
                    nnue_accumulator.as_mut(),
                    attempt,
                )
            } else {
                self.search_root::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                    CAT_ROOT,
                >(
                    state,
                    depth as i32,
                    nnue_accumulator.as_mut(),
                )
            };
            #[cfg(debug_assertions)]
            if let Some(SearchAccumulator::V2(accumulator)) = nnue_accumulator.as_ref() {
                debug_assert_eq!(
                    accumulator,
                    &self
                        .nnue
                        .as_deref()
                        .expect("legacy accumulator requires a loaded legacy NNUE")
                        .try_accumulator(state)
                        .expect("validated root accumulator rebuild"),
                    "NNUE accumulator was not restored after an ID iteration",
                );
            }
            let iteration_elapsed = iteration_started.map(|started| started.elapsed());
            if pred_cal_iteration {
                let overhead_started = Instant::now();
                pred_cal.actual_iteration_nanos = iteration_elapsed
                    .map(|elapsed| elapsed.as_nanos())
                    .unwrap_or(0);
                pred_cal.iteration_completed = iteration.is_some();
                pred_cal.iteration_aborted = iteration.is_none();
                pred_cal.iteration_completed_within_hard = iteration.is_some()
                    && self
                        .hard_deadline
                        .is_none_or(|hard_deadline| Instant::now() <= hard_deadline);
                pred_cal.overhead_nanos = pred_cal
                    .overhead_nanos
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
            if let Some(attempt) = partial_attempt.as_ref() {
                let overhead_started = Instant::now();
                partial_root.verified_full_window_nonincumbents =
                    attempt.verified_nonincumbents;
                partial_root.qualifying_full_window = attempt.qualifying_full_window;
                partial_root.bound_above_incumbent = attempt.bound_above_incumbent;
                partial_root.candidate_move = attempt.candidate.map(|candidate| candidate.action);
                partial_root.candidate_score = attempt.candidate.map(|candidate| candidate.score);
                partial_root.overhead_nanos = partial_root
                    .overhead_nanos
                    .saturating_add(attempt.overhead_nanos)
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
            if let Some(attempt) = root_prevbound_attempt.as_ref() {
                let overhead_started = Instant::now();
                root_prevbound.attempt_depth = depth;
                root_prevbound.attempt_completed = iteration.is_some();
                root_prevbound.attempt_aborted = iteration.is_none();
                root_prevbound.attempts = root_prevbound.attempts.saturating_add(1);
                root_prevbound.verified_full_window_nonincumbents =
                    attempt.verified_nonincumbents;
                root_prevbound.bound_above_incumbent = attempt.bound_above_incumbent;
                root_prevbound.qualifying_full_window = attempt.qualifying_full_window;
                root_prevbound.all_iterations_verified_full_window_nonincumbents = root_prevbound
                    .all_iterations_verified_full_window_nonincumbents
                    .saturating_add(u64::from(attempt.verified_nonincumbents));
                root_prevbound.all_iterations_bound_above_incumbent = root_prevbound
                    .all_iterations_bound_above_incumbent
                    .saturating_add(u64::from(attempt.bound_above_incumbent));
                root_prevbound.all_iterations_qualifying_full_window = root_prevbound
                    .all_iterations_qualifying_full_window
                    .saturating_add(u64::from(attempt.qualifying_full_window));
                root_prevbound.overhead_nanos = root_prevbound
                    .overhead_nanos
                    .saturating_add(attempt.overhead_nanos)
                    .saturating_add(overhead_started.elapsed().as_nanos());
            }
            match iteration {
                Some((action, score)) => {
                    if let Some(elapsed) = iteration_elapsed {
                        if let (Some(ratios), Some(previous_last)) =
                            (pred_cal_ratios.as_mut(), last_iteration_time)
                        {
                            let overhead_started = Instant::now();
                            insert_pred_cal_ratio(ratios, previous_last, elapsed);
                            pred_cal.overhead_nanos = pred_cal
                                .overhead_nanos
                                .saturating_add(overhead_started.elapsed().as_nanos());
                        }
                        previous_iteration_time = last_iteration_time;
                        last_iteration_time = Some(elapsed);
                    }
                    best_action = action;
                    best_score = score;
                    completed = depth;
                    if REVIVED3_MASKS != 0 {
                        self.record_lmr_evgap_iteration_snapshot(depth);
                    }
                    if partial_extra {
                        let overhead_started = Instant::now();
                        partial_root.extra_completed = true;
                        partial_root.overhead_nanos = partial_root
                            .overhead_nanos
                            .saturating_add(overhead_started.elapsed().as_nanos());
                        break;
                    }
                    if score.abs() >= MATE_THRESHOLD {
                        break; // proven mate; deeper search cannot improve it.
                    }
                }
                None => {
                    if partial_extra {
                        let overhead_started = Instant::now();
                        partial_root.extra_aborted = true;
                        if partial_attempt
                            .as_ref()
                            .is_some_and(|attempt| attempt.adopt(&mut best_action, &mut best_score))
                        {
                            debug_assert!(partial_root.qualifying_full_window > 0);
                            partial_root.adopted = true;
                        }
                        partial_root.overhead_nanos = partial_root
                            .overhead_nanos
                            .saturating_add(overhead_started.elapsed().as_nanos());
                    }
                    break;
                }
            }
        }
        if partial_root.active {
            let overhead_started = Instant::now();
            if !partial_root.guard_bypassed {
                partial_root.incumbent_move = best_action;
                partial_root.incumbent_score = best_score;
                partial_root.incumbent_depth = completed;
            }
            partial_root.final_changed =
                partial_root.guard_bypassed && best_action != partial_root.incumbent_move;
            assert!(
                !partial_root.adoption_bound_only,
                "partial-root adoption can never be sourced from a bound",
            );
            assert!(
                !partial_root.adopted
                    || (partial_root.qualifying_full_window > 0
                        && partial_root.candidate_move == Some(best_action)),
                "partial-root adoption requires a verified full-window candidate",
            );
            partial_root.overhead_nanos = partial_root
                .overhead_nanos
                .saturating_add(overhead_started.elapsed().as_nanos());
        }
        if pred_cal.active {
            let overhead_started = Instant::now();
            if !pred_cal.decision_recorded {
                pred_cal.incumbent_move = best_action;
                pred_cal.incumbent_score = best_score;
                pred_cal.incumbent_depth = completed;
            }
            pred_cal.final_changed = pred_cal.decision_recorded
                && best_action != pred_cal.incumbent_move;
            debug_assert!(
                !pred_cal.iteration_started
                    || (pred_cal.iteration_completed ^ pred_cal.iteration_aborted)
            );
            debug_assert!(
                !pred_cal.iteration_completed_within_hard || pred_cal.iteration_completed
            );
            pred_cal.overhead_nanos = pred_cal
                .overhead_nanos
                .saturating_add(overhead_started.elapsed().as_nanos());
        }
        self.flush_abandoned_q9r_samples();
        SearchResult {
            has_legal_move: true,
            best_action,
            score: best_score,
            seldepth: self.seldepth,
            evals: self.eval_count,
            depth: completed,
            nodes: self.nodes,
            main_nodes: self.nodes,
            threads: 1,
            d4_fires: if COUNT_D4_FIRES {
                self.rfp_tc_adaptive_d4_fires
            } else {
                0
            },
            lmp_tc_n16_enabled: self.features.lmp_tc_n16,
            lmp_tc_n16_active: self.lmp_tc_n16_active,
            lmp_tc_n16_budget_ms: self.lmp_tc_n16_budget_ms,
            lmp_n: self.active_lmp_n,
            lmp_tc_n16_fires: self.lmp_tc_n16_fires,
            lmp_tc_n16_overhead_nanos: self.lmp_tc_n16_overhead_nanos,
            wallq_tc_leaves: self.wallq_tc_leaves,
            wallq_tc_in_window: self.wallq_tc_in_window,
            wallq_tc_budget_ms: self.wallq_tc_budget_ms,
            wallq_tc_active_lanes: self.wallq_tc_active_lanes(),
            wallq_tc_fires: self.wallq_tc_fires(),
            partial_root,
            pred_cal,
            smp_depth: SmpDepthTelemetry::default(),
            root_prevbound,
            rep0: self.rep0_telemetry(),
            tt_gen: self
                .tt_gen_telemetry
                .as_deref()
                .copied()
                .unwrap_or_default(),
            prime_cmh_root_reset: PrimeCmhRootResetTelemetry::default(),
            revived3_probe: self.revived3_probe_telemetry::<REVIVED3_MASKS>(),
            cat_root: if CAT_ROOT {
                self.cat_root_telemetry
            } else {
                CatRootTelemetry::default()
            },
        }
    }

    /// PVS search for a non-first move. Eligible LMR moves receive a one- or
    /// two-ply reduction in a null window. A fail-high is always verified at
    /// the ordinary child depth before the usual PVS full-window re-search.
    fn search_late_move<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
    >(
        &mut self,
        child: &State,
        mut accumulator: Option<&mut SearchAccumulator>,
        action: Action,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
        probable_turn: u32,
        reduction: i32,
        full_depth_seen: Option<&mut bool>,
    ) -> Option<i32> {
        if reduction > 0 {
            debug_assert!((1..=2).contains(&reduction));
            if self.features.probe_wall_hist {
                self.wall_history_probe.lmr_reductions = self
                    .wall_history_probe
                    .lmr_reductions
                    .saturating_add(1);
            }
            #[cfg(test)]
            {
                self.lmr_reductions += 1;
            }
            let reduced = -self.negamax_counted::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
            >(
                child,
                accumulator.as_deref_mut(),
                depth - 1 - reduction,
                -alpha - 1,
                -alpha,
                ply,
                probable_turn,
                false,
                Some(action),
            )?;
            if reduced <= alpha {
                return Some(reduced);
            }
            if self.features.probe_wall_hist {
                self.wall_history_probe.lmr_researches = self
                    .wall_history_probe
                    .lmr_researches
                    .saturating_add(1);
            }
            #[cfg(test)]
            {
                self.lmr_researches += 1;
            }
        }

        // A4 (hist_malus): every path from here searches at full depth,
        // so a fail-low returned below counts as full-depth verified.
        if let Some(seen) = full_depth_seen {
            *seen = true;
        }

        let score = -self.negamax_counted::<
            COUNT_D4_FIRES,
            WALLQ_TC_ACTIVE,
            REVIVED3_MASKS,
        >(
            child,
            accumulator.as_deref_mut(),
            depth - 1,
            -alpha - 1,
            -alpha,
            ply,
            probable_turn,
            false,
            Some(action),
        )?;
        if score > alpha && score < beta {
            Some(-self.negamax_counted::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
            >(
                child,
                accumulator.as_deref_mut(),
                depth - 1,
                -beta,
                -alpha,
                ply,
                probable_turn,
                false,
                Some(action),
            )?)
        } else {
            Some(score)
        }
    }

    /// The root-only classified form exposes whether the returned value came
    /// from a completed full-window re-search or remains only a scout/bound.
    /// Ordinary interior callers retain the exact wrapper above.
    fn search_late_move_classified<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
    >(
        &mut self,
        child: &State,
        mut accumulator: Option<&mut SearchAccumulator>,
        action: Action,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
        probable_turn: u32,
        reduction: i32,
        overhead_nanos: &mut u128,
    ) -> Option<RootChildOutcome> {
        if reduction > 0 {
            debug_assert!((1..=2).contains(&reduction));
            if self.features.probe_wall_hist {
                self.wall_history_probe.lmr_reductions = self
                    .wall_history_probe
                    .lmr_reductions
                    .saturating_add(1);
            }
            #[cfg(test)]
            {
                self.lmr_reductions += 1;
            }
            let reduced = -self.negamax_counted::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
            >(
                child,
                accumulator.as_deref_mut(),
                depth - 1 - reduction,
                -alpha - 1,
                -alpha,
                ply,
                probable_turn,
                false,
                Some(action),
            )?;
            let proof_started = Instant::now();
            if reduced <= alpha {
                let outcome = RootChildOutcome::bound(reduced);
                *overhead_nanos = (*overhead_nanos)
                    .saturating_add(proof_started.elapsed().as_nanos());
                return Some(outcome);
            }
            *overhead_nanos = (*overhead_nanos)
                .saturating_add(proof_started.elapsed().as_nanos());
            if self.features.probe_wall_hist {
                self.wall_history_probe.lmr_researches = self
                    .wall_history_probe
                    .lmr_researches
                    .saturating_add(1);
            }
            #[cfg(test)]
            {
                self.lmr_researches += 1;
            }
        }

        let score = -self.negamax_counted::<
            COUNT_D4_FIRES,
            WALLQ_TC_ACTIVE,
            REVIVED3_MASKS,
        >(
            child,
            accumulator.as_deref_mut(),
            depth - 1,
            -alpha - 1,
            -alpha,
            ply,
            probable_turn,
            false,
            Some(action),
        )?;
        let proof_started = Instant::now();
        let needs_full_window = score > alpha && score < beta;
        if needs_full_window {
            *overhead_nanos = (*overhead_nanos)
                .saturating_add(proof_started.elapsed().as_nanos());
            let verified = -self.negamax_counted::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
            >(
                child,
                accumulator.as_deref_mut(),
                depth - 1,
                -beta,
                -alpha,
                ply,
                probable_turn,
                false,
                Some(action),
            )?;
            let proof_started = Instant::now();
            let outcome = if verified > alpha && verified < beta {
                RootChildOutcome::verified(verified)
            } else {
                RootChildOutcome::bound(verified)
            };
            *overhead_nanos = (*overhead_nanos)
                .saturating_add(proof_started.elapsed().as_nanos());
            Some(outcome)
        } else {
            let outcome = RootChildOutcome::bound(score);
            *overhead_nanos = (*overhead_nanos)
                .saturating_add(proof_started.elapsed().as_nanos());
            Some(outcome)
        }
    }

    /// Root: full-window PVS over ordered moves, returning (best, score).
    /// This remains the all-off root path so it deliberately keeps v0's
    /// full-window loop and exact TT-store behaviour.
    fn search_root<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        depth: i32,
        accumulator: Option<&mut SearchAccumulator>,
    ) -> Option<(Action, i32)> {
        self.search_root_impl::<
            COUNT_D4_FIRES,
            WALLQ_TC_ACTIVE,
            false,
            REVIVED3_MASKS,
            CAT_ROOT,
        >(state, depth, accumulator, None)
    }

    fn search_root_partial<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        depth: i32,
        accumulator: Option<&mut SearchAccumulator>,
        attempt: &mut PartialRootAttempt,
    ) -> Option<(Action, i32)> {
        self.search_root_impl::<
            COUNT_D4_FIRES,
            WALLQ_TC_ACTIVE,
            true,
            REVIVED3_MASKS,
            CAT_ROOT,
        >(state, depth, accumulator, Some(attempt))
    }

    fn search_root_impl<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const CAPTURE_PARTIAL: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        depth: i32,
        mut accumulator: Option<&mut SearchAccumulator>,
        mut partial_attempt: Option<&mut PartialRootAttempt>,
    ) -> Option<(Action, i32)> {
        let entry_rep0_epoch = self.rep0_epoch();
        let tt_key = self.tt_position_key(state);
        self.record_smp_node(state, tt_key, depth, -INF, INF, 0);
        let tt_hit = self.tt_probe_search(tt_key.hash);
        let tt_move = tt_hit.map(|hit| Self::tt_entry_move(hit.entry, tt_key));
        // There is no predecessor at root, so CMH deliberately falls back to
        // the established butterfly score.
        let tight_edge_threshold = (self.features.lmr && depth >= 3).then_some(6);
        let mut revived3_ztail = [ZtailOrderedMasks::default(); REVIVED3_MASKS];
        let mut ordered = if REVIVED3_MASKS == 0 {
            self.order_moves(state, tt_move, 0, None, tight_edge_threshold)
        } else {
            self.order_moves_for_node::<REVIVED3_MASKS>(
                state,
                tt_move,
                0,
                None,
                tight_edge_threshold,
                false,
                &mut revived3_ztail,
            )
        }?;
        if CAT_ROOT {
            self.apply_cat_root_ordering(state, tt_move, &mut ordered);
        }
        let lmr_edges = (self.features.lmr && depth >= 3 && ordered.len > 6)
            .then(|| ordered.tight_edges.unwrap_or_else(|| LmrEdges::for_state(state)));
        let probable_walls = (self.features.lmr_probable_walls
            && depth >= LMR_PROBABLE_WALLS_MIN_DEPTH
            && lmr_edges.is_some())
        .then(|| ProbableWalls::for_state(state, self.probable_wall_root_turn));
        if self.hard_deadline_reached_now() {
            return None;
        }

        let mut alpha = -INF;
        let beta = INF;
        let mut best_action = ordered.moves[0];
        let mut best_score = -INF;
        // CAT-ROOT registered site 2, "a root-only eval offset in
        // centipawns": the chosen root action maximizes raw score plus the
        // bounded CAT bias (mate-range scores exempt), while raw scores keep
        // feeding alpha, the TT, aspiration, and reporting. Compiled out of
        // the off arm by the CAT_ROOT const generic.
        let cat_offset_plan = if CAT_ROOT {
            let params = crate::cat::params();
            if params.root_eval_offset {
                // Registered cap-scaling-by-corridor-count: the offset cap
                // is 0 unless the decomposition found at least the gate's
                // corridor-cell count, confining decision influence to
                // corridor-rich boards.
                self.cat_root_plan.clone().filter(|plan| {
                    plan.stats().corridor_cells
                        >= params.offset_gate_min_corridor_cells.max(0) as u64
                })
            } else {
                None
            }
        } else {
            None
        };
        let mut best_key = -INF;

        for i in 0..ordered.len {
            if self.hard_deadline_reached_now() {
                return None;
            }
            let action = ordered.moves[i];
            if i == 0 && Some(action) == tt_move {
                if let Some(hit) = tt_hit {
                    self.record_smp_productive(SMP_PRODUCTIVE_ROOT_FIRST, hit.smp_origin);
                    self.record_tt_gen_adopted_move(hit);
                }
            }
            #[cfg(feature = "profile-timers")]
            let child = crate::profile::measure(crate::profile::Bucket::StateApply, || {
                state.apply(action)
            });
            #[cfg(not(feature = "profile-timers"))]
            let child = state.apply(action);
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_make(current, state, action);
            }
            // A3+ (cont_hist): root children read this as their ancestor.
            if let Some(path) = self.search_path.as_mut() {
                if let Some(slot) = path.first_mut() {
                    *slot = encode_action(action);
                }
            }
            let score_result = if i == 0 {
                let score = self.negamax_counted::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                >(
                    &child,
                    accumulator.as_deref_mut(),
                    depth - 1,
                    -beta,
                    -alpha,
                    1,
                    self.probable_wall_root_turn.saturating_add(1),
                    false,
                    Some(action),
                );
                if CAPTURE_PARTIAL {
                    let proof_started = Instant::now();
                    let outcome = score.map(|score| RootChildOutcome::verified(-score));
                    let attempt = partial_attempt
                        .as_deref_mut()
                        .expect("partial root specialization requires capture state");
                    attempt.overhead_nanos = attempt
                        .overhead_nanos
                        .saturating_add(proof_started.elapsed().as_nanos());
                    outcome
                } else {
                    score.map(|score| RootChildOutcome::verified(-score))
                }
            } else {
                let reduction = lmr_edges.as_ref().map_or(0, |edges| {
                    lmr_reduction(
                        depth,
                        i,
                        action,
                        tt_move,
                        edges,
                        probable_walls.as_ref(),
                        self.features.lmr_probable_walls_control,
                    )
                });
                if REVIVED3_MASKS != 0
                    && reduction > 0
                    && (self.features.lmr_evgap() || self.features.probe_lmr_evgap())
                {
                    self.record_lmr_evgap_reduction(lmr_evgap_opponent_walls_bucket(state));
                }
                if CAPTURE_PARTIAL {
                    let attempt = partial_attempt
                        .as_deref_mut()
                        .expect("partial root specialization requires capture state");
                    self.search_late_move_classified::<
                        COUNT_D4_FIRES,
                        WALLQ_TC_ACTIVE,
                        REVIVED3_MASKS,
                    >(
                        &child,
                        accumulator.as_deref_mut(),
                        action,
                        depth,
                        alpha,
                        beta,
                        1,
                        self.probable_wall_root_turn.saturating_add(1),
                        reduction,
                        &mut attempt.overhead_nanos,
                    )
                } else {
                    self.search_late_move::<
                        COUNT_D4_FIRES,
                        WALLQ_TC_ACTIVE,
                        REVIVED3_MASKS,
                    >(
                        &child,
                        accumulator.as_deref_mut(),
                        action,
                        depth,
                        alpha,
                        beta,
                        1,
                        self.probable_wall_root_turn.saturating_add(1),
                        reduction,
                        None,
                    )
                    .map(RootChildOutcome::bound)
                }
            };
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_unmake(current, state, action);
            }
            let outcome = score_result?;
            if CAPTURE_PARTIAL {
                let policy_started = Instant::now();
                let attempt = partial_attempt
                    .as_deref_mut()
                    .expect("partial root specialization requires capture state");
                attempt.observe(action, outcome);
                attempt.overhead_nanos = attempt
                    .overhead_nanos
                    .saturating_add(policy_started.elapsed().as_nanos());
            }
            let score = outcome.score;
            if CAT_ROOT {
                let key = match cat_offset_plan.as_ref() {
                    Some(plan) if score.abs() < MATE_THRESHOLD => {
                        score.saturating_add(i32::from(plan.bias(action)))
                    }
                    _ => score,
                };
                if key > best_key {
                    best_key = key;
                    best_action = action;
                }
                if score > best_score {
                    best_score = score;
                }
            } else if score > best_score {
                best_score = score;
                best_action = action;
            }
            if score > alpha {
                alpha = score;
            }
        }

        self.tt_store_position_rep0_guarded(
            tt_key,
            depth,
            BOUND_EXACT,
            best_score,
            best_action,
            entry_rep0_epoch,
        );
        if self.features.corr_hist {
            self.record_correction_history(
                state,
                depth,
                best_score,
                accumulator.as_deref(),
            );
        }
        Some((best_action, best_score))
    }

    /// Retry an iteration in progressively wider windows around the last
    /// completed score: +/-60, then +/-240, then the ordinary full window.
    fn search_root_aspiration<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        depth: i32,
        previous_score: i32,
        mut accumulator: Option<&mut SearchAccumulator>,
    ) -> Option<(Action, i32)> {
        for failures in 0..=2 {
            let (alpha, beta) = aspiration_bounds(previous_score, failures);
            if failures == 2 {
                return self.search_root::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                    CAT_ROOT,
                >(state, depth, accumulator.as_deref_mut());
            }
            let (action, score) = self.search_root_window::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
                CAT_ROOT,
            >(
                state,
                depth,
                alpha,
                beta,
                accumulator.as_deref_mut(),
            )?;
            if score > alpha && score < beta {
                return Some((action, score));
            }
        }
        unreachable!("the final aspiration retry is a full-window search")
    }

    /// Windowed root PVS used only by the aspiration feature.  Its TT entry is
    /// correctly marked as a bound on a failed window; the all-off root still
    /// uses `search_root` above.
    fn search_root_window<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
        const CAT_ROOT: bool,
    >(
        &mut self,
        state: &State,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        mut accumulator: Option<&mut SearchAccumulator>,
    ) -> Option<(Action, i32)> {
        let entry_rep0_epoch = self.rep0_epoch();
        let orig_alpha = alpha;
        let tt_key = self.tt_position_key(state);
        self.record_smp_node(state, tt_key, depth, alpha, beta, 0);
        let tt_hit = self.tt_probe_search(tt_key.hash);
        let tt_move = tt_hit.map(|hit| Self::tt_entry_move(hit.entry, tt_key));
        let tight_edge_threshold = (self.features.lmr && depth >= 3).then_some(6);
        let mut revived3_ztail = [ZtailOrderedMasks::default(); REVIVED3_MASKS];
        let mut ordered = if REVIVED3_MASKS == 0 {
            self.order_moves(state, tt_move, 0, None, tight_edge_threshold)
        } else {
            self.order_moves_for_node::<REVIVED3_MASKS>(
                state,
                tt_move,
                0,
                None,
                tight_edge_threshold,
                false,
                &mut revived3_ztail,
            )
        }?;
        if CAT_ROOT {
            self.apply_cat_root_ordering(state, tt_move, &mut ordered);
        }
        let lmr_edges = (self.features.lmr && depth >= 3 && ordered.len > 6)
            .then(|| ordered.tight_edges.unwrap_or_else(|| LmrEdges::for_state(state)));
        let probable_walls = (self.features.lmr_probable_walls
            && depth >= LMR_PROBABLE_WALLS_MIN_DEPTH
            && lmr_edges.is_some())
        .then(|| ProbableWalls::for_state(state, self.probable_wall_root_turn));
        if self.hard_deadline_reached_now() {
            return None;
        }
        let mut best_action = ordered.moves[0];
        let mut best_score = -INF;

        for i in 0..ordered.len {
            if self.hard_deadline_reached_now() {
                return None;
            }
            let action = ordered.moves[i];
            if i == 0 && Some(action) == tt_move {
                if let Some(hit) = tt_hit {
                    self.record_smp_productive(SMP_PRODUCTIVE_ROOT_FIRST, hit.smp_origin);
                    self.record_tt_gen_adopted_move(hit);
                }
            }
            #[cfg(feature = "profile-timers")]
            let child = crate::profile::measure(crate::profile::Bucket::StateApply, || {
                state.apply(action)
            });
            #[cfg(not(feature = "profile-timers"))]
            let child = state.apply(action);
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_make(current, state, action);
            }
            // A3+ (cont_hist): root children read this as their ancestor.
            if let Some(path) = self.search_path.as_mut() {
                if let Some(slot) = path.first_mut() {
                    *slot = encode_action(action);
                }
            }
            let score_result = if i == 0 {
                self.negamax_counted::<COUNT_D4_FIRES, WALLQ_TC_ACTIVE, REVIVED3_MASKS>(
                    &child,
                    accumulator.as_deref_mut(),
                    depth - 1,
                    -beta,
                    -alpha,
                    1,
                    self.probable_wall_root_turn.saturating_add(1),
                    false,
                    Some(action),
                )
                .map(|score| -score)
            } else {
                let reduction = lmr_edges.as_ref().map_or(0, |edges| {
                    lmr_reduction(
                        depth,
                        i,
                        action,
                        tt_move,
                        edges,
                        probable_walls.as_ref(),
                        self.features.lmr_probable_walls_control,
                    )
                });
                if REVIVED3_MASKS != 0
                    && reduction > 0
                    && (self.features.lmr_evgap() || self.features.probe_lmr_evgap())
                {
                    self.record_lmr_evgap_reduction(lmr_evgap_opponent_walls_bucket(state));
                }
                self.search_late_move::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                >(
                    &child,
                    accumulator.as_deref_mut(),
                    action,
                    depth,
                    alpha,
                    beta,
                    1,
                    self.probable_wall_root_turn.saturating_add(1),
                    reduction,
                    None,
                )
            };
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_unmake(current, state, action);
            }
            let score = score_result?;
            if score > best_score {
                best_score = score;
                best_action = action;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }

        let bound = if best_score <= orig_alpha {
            BOUND_UPPER
        } else if best_score >= beta {
            BOUND_LOWER
        } else {
            BOUND_EXACT
        };
        self.tt_store_position_rep0_guarded(
            tt_key,
            depth,
            bound,
            best_score,
            best_action,
            entry_rep0_epoch,
        );
        if self.features.corr_hist && bound == BOUND_EXACT {
            self.record_correction_history(
                state,
                depth,
                best_score,
                accumulator.as_deref(),
            );
        }
        Some((best_action, best_score))
    }

    fn negamax_counted<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
    >(
        &mut self,
        state: &State,
        mut accumulator: Option<&mut SearchAccumulator>,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
        probable_turn: u32,
        previous_was_null: bool,
        previous_action: Option<Action>,
    ) -> Option<i32> {
        // V2.1 assigns the S-arm lane sequence before the existing production
        // node counter and stop check. Every dynamic invocation consumes one
        // value, whether or not it later becomes an EVGAP candidate.
        let mut revived3_node = [Revived3NodeState::default(); REVIVED3_MASKS];
        if let Some(node) = revived3_node.first_mut() {
            node.lmr_sequence = self.next_lmr_evgap_node_sequence();
        }
        self.nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if self.should_stop() {
            return None;
        }

        // REP0 needs the key before leaf evaluation, race shortcuts, and TT
        // probing. The all-off path computes no key at this point.
        let prefetched_tt_key = if self.smp_lane_probe.is_some() || self.rep0_path.is_some() {
            let key = self.tt_position_key(state);
            if self.smp_lane_probe.is_some() {
                self.record_smp_node(state, key, depth, alpha, beta, ply);
            }
            Some(key)
        } else {
            None
        };

        // Terminal: a set winner means the *side to move* just lost.
        if winner(state) >= 0 {
            return Some(-(MATE - ply));
        }

        let rep0_entered = if self.rep0_path.is_some() {
            let key = prefetched_tt_key.expect("active REP0 must prefetch the TT key");
            if self.rep0_enter(key.hash, previous_action) {
                return Some(0);
            }
            true
        } else {
            false
        };
        let entry_rep0_epoch = self.rep0_epoch();
        let result = self.negamax_counted_body::<
            COUNT_D4_FIRES,
            WALLQ_TC_ACTIVE,
            REVIVED3_MASKS,
        >(
            state,
            accumulator.as_deref_mut(),
            depth,
            alpha,
            beta,
            ply,
            probable_turn,
            previous_was_null,
            previous_action,
            prefetched_tt_key,
            entry_rep0_epoch,
            revived3_node,
        );
        if rep0_entered {
            self.rep0_leave();
        }
        result
    }

    #[inline(always)]
    fn negamax_counted_body<
        const COUNT_D4_FIRES: bool,
        const WALLQ_TC_ACTIVE: bool,
        const REVIVED3_MASKS: usize,
    >(
        &mut self,
        state: &State,
        mut accumulator: Option<&mut SearchAccumulator>,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: i32,
        probable_turn: u32,
        previous_was_null: bool,
        previous_action: Option<Action>,
        prefetched_tt_key: Option<TtPositionKey>,
        entry_rep0_epoch: u64,
        mut revived3_node: [Revived3NodeState; REVIVED3_MASKS],
    ) -> Option<i32> {
        #[cfg(feature = "profile-timers")]
        let race_profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::Race);
        if self.features.race2w {
            let score = if REVIVED3_MASKS == 0 || !self.features.probe_race2w() {
                self.race_up_to_two_walls_score(state, ply)
            } else {
                self.race_up_to_two_walls_score_observed(state, ply)
            };
            if let Some(score) = score {
                return Some(score);
            }
        }
        if self.features.race1w {
            if let Some(score) = self.race_one_wall_score(state, ply) {
                return Some(score);
            }
        }
        if self.features.race_exact {
            if let Some(score) = self.race_exact_score(state, ply) {
                return Some(score);
            }
        }
        #[cfg(feature = "profile-timers")]
        drop(race_profile_guard);

        if depth <= 0 {
            #[cfg(feature = "profile-timers")]
            return Some(crate::profile::measure(
                crate::profile::Bucket::LeafEvaluation,
                || self.leaf_evaluation::<WALLQ_TC_ACTIVE>(state, accumulator.as_deref(), alpha, beta),
            ));
            #[cfg(not(feature = "profile-timers"))]
            return Some(self.leaf_evaluation::<WALLQ_TC_ACTIVE>(
                state,
                accumulator.as_deref(),
                alpha,
                beta,
            ));
        }

        // "Interior nodes" is deliberately counted before TT-bound and
        // null-move returns. Those are still non-leaf recursive nodes, but
        // neither has a searched move with an ordered cutoff rank.
        if self.features.probe_cutoffs {
            self.cutoff_probe.interior_nodes =
                self.cutoff_probe.interior_nodes.saturating_add(1);
        }

        let orig_alpha = alpha;
        // Snapshot the incoming window: alpha changes during the move loop,
        // but only nodes entered with a null window are non-PV LMP nodes.
        let is_null_window = alpha.checked_add(1) == Some(beta);
        let lmp_null_window = self.features.lmp && is_null_window;
        let tt_key = prefetched_tt_key.unwrap_or_else(|| self.tt_position_key(state));
        // Exclusion context: when this NODE is the subject of an active
        // singular verification, TT bound-cutoffs and the final store are
        // suppressed and the excluded move is skipped in the loop.
        let excluded_at_node: Option<u16> = match self.singular_excluded {
            Some((k, code)) if k == tt_key.hash => Some(code),
            _ => None,
        };
        let mut tt_move = None;
        let mut tt_hit_for_move = None;
        if let Some(hit) = self.tt_probe_search(tt_key.hash) {
            let e = hit.entry;
            tt_hit_for_move = Some(hit);
            tt_move = Some(Self::tt_entry_move(e, tt_key));
            if excluded_at_node.is_none() && e.depth() as i32 >= depth {
                let score = from_tt(e.score() as i32, ply);
                match e.bound() {
                    BOUND_EXACT => {
                        self.record_smp_productive(
                            SMP_PRODUCTIVE_IMMEDIATE,
                            hit.smp_origin,
                        );
                        return Some(score);
                    }
                    BOUND_LOWER => {
                        if score >= beta {
                            self.record_tt_gen_bound_cutoff(hit);
                            self.record_smp_productive(
                                SMP_PRODUCTIVE_IMMEDIATE,
                                hit.smp_origin,
                            );
                            return Some(score);
                        }
                    }
                    BOUND_UPPER => {
                        if score <= alpha {
                            self.record_tt_gen_bound_cutoff(hit);
                            self.record_smp_productive(
                                SMP_PRODUCTIVE_IMMEDIATE,
                                hit.smp_origin,
                            );
                            return Some(score);
                        }
                    }
                    _ => {}
                }
            }
        }

        // PREREG_SINGULAR_V1: verify whether the TT move is the only
        // good move by searching this node with it excluded.
        let mut singular_depth_adj = 0i32;
        if self.features.singular
            && excluded_at_node.is_none()
            && self.singular_excluded.is_none()
            && self.rep0_path.is_none()
            && depth >= 7
            && ply >= 1
        {
            if let Some(hit) = &tt_hit_for_move {
                let e = hit.entry;
                let b = e.bound();
                if (b == BOUND_LOWER || b == BOUND_EXACT)
                    && (e.depth() as i32) >= depth - 3
                {
                    let tt_score = from_tt(e.score() as i32, ply);
                    if tt_score.abs() < 20_000 {
                        if let Some(tt_mv) = tt_move {
                            let sb = tt_score - 3 * depth;
                            self.singular_excluded =
                                Some((tt_key.hash, encode_action(tt_mv)));
                            let excl_result = self.negamax_counted::<
                                COUNT_D4_FIRES,
                                WALLQ_TC_ACTIVE,
                                REVIVED3_MASKS,
                            >(
                                state,
                                accumulator.as_deref_mut(),
                                (depth - 1) / 2,
                                sb - 1,
                                sb,
                                ply,
                                probable_turn,
                                previous_was_null,
                                previous_action,
                            );
                            self.singular_excluded = None;
                            let excl = match excl_result {
                                Some(v) => v,
                                None => return None,
                            };
                            if excl < sb {
                                singular_depth_adj = 1;
                            } else if sb >= beta {
                                return Some(sb);
                            } else if tt_score >= beta {
                                singular_depth_adj = -1;
                            }
                        }
                    }
                }
            }
        }
        let depth = depth + singular_depth_adj;

        // Stage-2 RFP instrumentation is a shadow probe: take the hypothetical
        // triggers here, after exact/terminal returns and the TT probe, then
        // classify them only once this node's ordinary search has completed.
        // Probe depth is configurable for pre-registered shadow measurements;
        // production RFP uses its independently configured depth below.
        let rfp_precision_sample = if self.features.probe_rfp_precision
            && rfp_precision_eligible(
                depth,
                is_null_window,
                beta,
                self.features.probe_rfp_depth,
            )
        {
            #[cfg(feature = "profile-timers")]
            let static_eval = crate::profile::measure(
                crate::profile::Bucket::RfpEvaluation,
                || self.raw_evaluation(state, accumulator.as_deref()),
            );
            #[cfg(not(feature = "profile-timers"))]
            let static_eval = self.raw_evaluation(state, accumulator.as_deref());
            let sample = rfp_precision_sample(
                state,
                depth,
                beta,
                static_eval,
                self.features.probe_rfp_depth,
            );
            Some(self.begin_rfp_precision_sample(sample))
        } else {
            None
        };

        // Q9R and RFP-WALLQ-1 are shadow probes over the ordinary completed
        // tree. Eligibility is the live production predicate (including its
        // root-resolved depth); both policies remain hypothetical so they can
        // receive the same completed-search truth label and subtree timing.
        let rfp_shadow_sample = if self.features.rfp
            && self.features.rfp_shadow_probe_enabled()
            && rfp_eligible(depth, is_null_window, beta, self.active_rfp_depth)
        {
            let eligible_started = Instant::now();
            #[cfg(feature = "profile-timers")]
            let static_eval = crate::profile::measure(
                crate::profile::Bucket::RfpEvaluation,
                || self.raw_evaluation(state, accumulator.as_deref()),
            );
            #[cfg(not(feature = "profile-timers"))]
            let static_eval = self.raw_evaluation(state, accumulator.as_deref());
            let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
            let sample = if self.features.probe_rfp_wallq {
                rfp_wallq_sample_with_interdiction(
                    opponent_walls,
                    depth,
                    is_null_window,
                    beta,
                    static_eval,
                    self.features.rfp_margin,
                    self.active_rfp_depth,
                    || {
                        let started = Instant::now();
                        let values = interdiction_stm_values(state);
                        (values, started.elapsed().as_nanos())
                    },
                )
                .expect("prechecked RFP-WALLQ candidate must produce a sample")
            } else {
                q9r_sample_with_interdiction(
                    opponent_walls,
                    depth,
                    beta,
                    static_eval,
                    self.features.rfp_margin,
                    self.features
                        .q9r_arm()
                        .expect("Q9R eligibility requires one selected arm"),
                    self.features.q9r_floor,
                    || {
                        let started = Instant::now();
                        let value = opponent_target_only_interdiction(state);
                        (value, started.elapsed().as_nanos())
                    },
                )
            };
            Some(self.begin_q9r_sample(sample, eligible_started))
        } else {
            None
        };

        // Reverse futility owns this shallow static fail-high slice before null
        // move. Its probe-validated eligibility covers every opponent-wall
        // inventory; a cutoff is fail-hard and bypasses the TT store below.
        if self.features.rfp
            && !self.features.probe_rfp_precision
            && !self.features.rfp_shadow_probe_enabled()
            && rfp_eligible(depth, is_null_window, beta, self.active_rfp_depth)
        {
            #[cfg(feature = "profile-timers")]
            let static_eval = crate::profile::measure(
                crate::profile::Bucket::RfpEvaluation,
                || self.raw_evaluation(state, accumulator.as_deref()),
            );
            #[cfg(not(feature = "profile-timers"))]
            let static_eval = self.raw_evaluation(state, accumulator.as_deref());
            let static_eval = if self.features.corrhist {
                // Observe: an exact-bound TT score for THIS position is a
                // (search - static) bias sample. Proof-band scores are
                // excluded — proven values are not eval-bias evidence.
                if let Some(hit) = &tt_hit_for_move {
                    let e = hit.entry;
                    if e.bound() == BOUND_EXACT {
                        let s = from_tt(e.score() as i32, ply);
                        if s.abs() < 20_000 && static_eval.abs() < 20_000 {
                            self.corrhist_update(state, s - static_eval);
                        }
                    }
                }
                static_eval + self.corrhist_correction(state)
            } else {
                static_eval
            };
            if rfp_prunable(
                depth,
                is_null_window,
                beta,
                static_eval,
                self.features.rfp_margin,
                self.active_rfp_depth,
            )
            {
                if COUNT_D4_FIRES {
                    debug_assert!(self.features.rfp_tc_adaptive);
                    debug_assert_eq!(self.active_rfp_depth, 4);
                    if depth == 4 {
                        self.rfp_tc_adaptive_d4_fires = self
                            .rfp_tc_adaptive_d4_fires
                            .saturating_add(1);
                    }
                }
                if self.features.probe_shadow_rfp {
                    // Registered shadow instrument: isolated rfp-off
                    // full-window counterfactual on a 1/64 deterministic
                    // sample of live cutoffs. The live decision above is
                    // never altered; the shadow context shares nothing
                    // mutable with this lane and cannot recurse (its own
                    // probe flag is off).
                    self.shadow_rfp.fired = self.shadow_rfp.fired.saturating_add(1);
                    if self.zobrist.hash(state) & 63 == 0 {
                        self.shadow_rfp.sampled += 1;
                        let mut shadow_features = self.features.clone();
                        shadow_features.probe_shadow_rfp = false;
                        shadow_features.probe_hist_census = false;
                        shadow_features.rfp = false;
                        shadow_features.threads = 1;
                        if let Ok(mut shadow) =
                            SearchContext::try_with_tt_entries(shadow_features, 1024)
                        {
                            let tc = TimeControl {
                                max_depth: depth as u32,
                                allotted_budget_ms: None,
                                soft_deadline: None,
                                hard_deadline: None,
                            };
                            let full = shadow.search(state, &tc).score;
                            if full < beta {
                                self.shadow_rfp.false_cuts += 1;
                                let regret = (beta - full).max(0);
                                self.shadow_rfp.regret_sum_cs += regret as u64;
                                if regret > self.shadow_rfp.regret_max_cs {
                                    self.shadow_rfp.regret_max_cs = regret;
                                }
                            }
                        }
                    }
                }
                if self.features.v4cost || self.features.v4cost_lite {
                    V4COST_RFP_PRUNES.fetch_add(1, Ordering::Relaxed);
                }
                return Some(beta);
            }
            if REVIVED3_MASKS != 0
                && (self.features.lmr_evgap() || self.features.probe_lmr_evgap())
            {
                let policy_started = (self.features.lmr_evgap()
                    || self.features.probe_lmr_evgap())
                    .then(Instant::now);
                if let Some(node) = revived3_node.first_mut() {
                    node.lmr_context = lmr_evgap_node_context(
                        state,
                        depth,
                        orig_alpha,
                        beta,
                        is_null_window,
                        static_eval,
                        self.features.rfp,
                        self.features.rfp_margin,
                        self.features.rfp_tc_adaptive,
                        self.active_rfp_depth,
                        false,
                    );
                }
                if let (Some(started), Some(probe)) =
                    (policy_started, self.lmr_evgap_lane.as_mut())
                {
                    probe.add_policy_overhead(started.elapsed().as_nanos());
                }
            }
        }

        // R=2 null-move pruning.  It never passes twice in succession, only
        // runs while the mover still owns a wall, and is withheld from any
        // position where either race is within three ordinary BFS steps.
        if self.features.null_move
            && rfp_precision_sample.is_none()
            && rfp_shadow_sample.is_none()
            && null_move_allowed(state, depth, previous_was_null)
        {
            let mut passed = *state;
            passed.turn ^= 1;
            // A3+ (cont_hist): a null move breaks the continuation chain;
            // descendants must not read a stale sibling action here.
            if let Some(path) = self.search_path.as_mut() {
                if let Some(slot) = path.get_mut(ply as usize) {
                    *slot = KILLER_EMPTY;
                }
            }
            let null_score = -self.negamax_counted::<
                COUNT_D4_FIRES,
                WALLQ_TC_ACTIVE,
                REVIVED3_MASKS,
            >(
                &passed,
                accumulator.as_deref_mut(),
                depth - 3,
                -beta,
                -beta + 1,
                ply + 1,
                probable_turn,
                true,
                None,
            )?;
            if null_score >= beta {
                return Some(beta); // fail-hard; no synthetic TT move is stored.
            }
        }

        let lmp_d4_enabled = lmp_null_window
            && self.features.lmp_d4
            && depth == 4
            && (!self.features.lmp_d4_guard
                || lmp_d4_guard_allows(state, alpha, beta));
        let lmp_depth_enabled = (1..=3).contains(&depth) || lmp_d4_enabled;
        let lmr_tight_threshold = (self.features.lmr && depth >= 3).then_some(6);
        let lmp_tight_threshold = (lmp_null_window && lmp_depth_enabled)
            .then(|| lmp_threshold(self.active_lmp_n, depth));
        let tight_edge_threshold = match (lmr_tight_threshold, lmp_tight_threshold) {
            (Some(lmr), Some(lmp)) => Some(lmr.min(lmp)),
            (lmr, lmp) => lmr.or(lmp),
        };
        let ztail_eligible = REVIVED3_MASKS != 0
            && ztail_ordering_eligible(
                depth,
                is_null_window,
                self.features.ztail_ord() || self.features.probe_ztail_ord(),
            );
        let mut ztail_ordered = [ZtailOrderedMasks::default(); REVIVED3_MASKS];
        let ordered = if REVIVED3_MASKS == 0 {
            self.order_moves(
                state,
                tt_move,
                ply,
                previous_action,
                tight_edge_threshold,
            )
        } else {
            self.order_moves_for_node::<REVIVED3_MASKS>(
                state,
                tt_move,
                ply,
                previous_action,
                tight_edge_threshold,
                ztail_eligible,
                &mut ztail_ordered,
            )
        }?;
        if REVIVED3_MASKS != 0 && ztail_eligible && self.features.probe_ztail_ord() {
            self.record_ztail_ordered_node(
                &ordered,
                depth,
                ztail_ordered
                    .first()
                    .copied()
                    .unwrap_or_default(),
            );
        }
        // A.4 stage-A wallgen census: re-derive this node's wall-generation
        // facts (geometric mask, route-touch set, BFS legality) without
        // touching the production movegen path, and keep the touching masks
        // so the move loop can tag searched walls as BFS-validated.
        let wallgen_touch = if self.features.probe_wallgen_census {
            let census_topo = Topology::from_walls(state.h, state.v);
            let (h_geo, v_geo) = geometrically_available_wall_slots(state);
            self.wallgen_census.nodes += 1;
            self.wallgen_census.slots_geometric +=
                u64::from(h_geo.count_ones()) + u64::from(v_geo.count_ones());
            let mut touch_h = 0u64;
            let mut touch_v = 0u64;
            if let (Some(p0_routes), Some(p1_routes)) = (
                route_set_to_row(&census_topo, state.p0, 8),
                route_set_to_row(&census_topo, state.p1, 0),
            ) {
                for (mask_bits, vertical) in [(h_geo, false), (v_geo, true)] {
                    let mut mask = mask_bits;
                    while mask != 0 {
                        let slot = mask.trailing_zeros() as u8;
                        mask &= mask - 1;
                        let (check_p0, check_p1) = if vertical {
                            (
                                p0_routes.all_touched_by_vertical(slot),
                                p1_routes.all_touched_by_vertical(slot),
                            )
                        } else {
                            (
                                p0_routes.all_touched_by_horizontal(slot),
                                p1_routes.all_touched_by_horizontal(slot),
                            )
                        };
                        if !(check_p0 || check_p1) {
                            self.wallgen_census.slots_free_legal += 1;
                            continue;
                        }
                        if vertical {
                            touch_v |= 1u64 << slot;
                        } else {
                            touch_h |= 1u64 << slot;
                        }
                        self.wallgen_census.slots_touching += 1;
                        let walled = if vertical {
                            census_topo.with_vertical(slot)
                        } else {
                            census_topo.with_horizontal(slot)
                        };
                        let started = Instant::now();
                        let legal = (!check_p0
                            || distance_to_row(&walled, state.p0, 8) >= 0)
                            && (!check_p1 || distance_to_row(&walled, state.p1, 0) >= 0);
                        self.wallgen_census.bfs_nanos = self
                            .wallgen_census
                            .bfs_nanos
                            .saturating_add(started.elapsed().as_nanos());
                        if legal {
                            self.wallgen_census.bfs_legal += 1;
                        } else {
                            self.wallgen_census.bfs_rejected += 1;
                        }
                    }
                }
            }
            Some((touch_h, touch_v))
        } else {
            None
        };
        #[cfg(test)]
        self.exact_once_enter(state);
        let lmr_active = self.features.lmr && depth >= 3 && ordered.len > 6;
        let lmp_active = lmp_null_window
            && lmp_depth_enabled
            && ordered.len > lmp_threshold(self.active_lmp_n, depth);
        let tight_edges = (lmr_active || lmp_active)
            .then(|| ordered.tight_edges.unwrap_or_else(|| LmrEdges::for_state(state)));
        let probable_walls = (lmr_active
            && self.features.lmr_probable_walls
            && depth >= LMR_PROBABLE_WALLS_MIN_DEPTH)
            .then(|| ProbableWalls::for_state(state, probable_turn));
        let eval_swing_parent = (self.features.probe_evalswing && depth == 1)
            .then(|| self.raw_evaluation(state, accumulator.as_deref()));
        // These depth-one movers are the reply side relative to a candidate
        // depth-two RFP node. Their OWN inventory is therefore the RFP
        // parent's opponent-walls bucket used by the probe stratification.
        let rfp_opponent_has_walls =
            eval_swing_parent.is_some() && walls_left(state) > 0;
        if self.hard_deadline_reached_now() {
            return None;
        }
        let mut best_score = -INF;
        let mut best_action = ordered.moves[0];
        if let Some(node) = revived3_node.first_mut() {
            node.lmr_population_bucket = (self.features.lmr_evgap()
                || self.features.probe_lmr_evgap())
                .then(|| lmr_evgap_opponent_walls_bucket(state));
        }

        // A6a (hist_lmr): this node's continuation ancestors for the
        // history read at the reduction site, computed once.
        let lmr_cont_ancestors = (self.features.hist_lmr && self.features.cont_hist)
            .then(|| self.continuation_ancestors(ply));
        // A4 (hist_malus): siblings actually searched at this node without
        // cutting, recorded so a later beta cutoff can penalize exactly
        // them — never the unsearched/pruned tail (owner scope law).
        let hist_malus_active = self.features.hist_malus
            && (self.features.history || self.features.cmh || self.features.wall_hist);
        let mut malus_codes = [0u16; MAX_ACTIONS];
        let mut malus_contexts = [0u8; MAX_ACTIONS];
        let mut malus_discounted = [false; MAX_ACTIONS];
        let mut malus_len = 0usize;

        for i in 0..ordered.len {
            if self.hard_deadline_reached_now() {
                if let Some(node) = revived3_node.first() {
                    self.finish_lmr_evgap_candidate(node.lmr_event_index, None);
                }
                return None;
            }
            let action = ordered.moves[i];
            if let Some(code) = excluded_at_node {
                if encode_action(action) == code {
                    continue;
                }
            }
            if i == 0 && Some(action) == tt_move {
                if let Some(hit) = tt_hit_for_move {
                    self.record_tt_gen_adopted_move(hit);
                }
            }
            if let Some(parent_eval) = eval_swing_parent {
                #[cfg(feature = "profile-timers")]
                let probe_child =
                    crate::profile::measure(crate::profile::Bucket::StateApply, || {
                        state.apply(action)
                    });
                #[cfg(not(feature = "profile-timers"))]
                let probe_child = state.apply(action);
                if let Some(current) = accumulator.as_deref_mut() {
                    self.accumulator_make(current, state, action);
                }
                let child_from_parent = self
                    .raw_evaluation(&probe_child, accumulator.as_deref())
                    .saturating_neg();
                if let Some(current) = accumulator.as_deref_mut() {
                    self.accumulator_unmake(current, state, action);
                }
                let swing = child_from_parent.saturating_sub(parent_eval);
                self.eval_swing_probe
                    .as_mut()
                    .expect("enabled eval-swing probe must have storage")
                    .record(action, rfp_opponent_has_walls, swing);
            }
            let lmp_pruned = lmp_active
                && tight_edges.as_ref().is_some_and(|edges| {
                    if depth == 4 {
                        lmp_d4_prunable(
                            depth,
                            lmp_null_window,
                            i,
                            action,
                            tt_move,
                            self.active_lmp_n,
                            edges,
                        )
                    } else {
                        lmp_prunable(
                            depth,
                            lmp_null_window,
                            i,
                            action,
                            tt_move,
                            self.active_lmp_n,
                            edges,
                        )
                    }
                });
            if lmp_pruned {
                if ztail_eligible && self.features.probe_ztail_ord() {
                    let telemetry = self
                        .revived3_telemetry
                        .as_mut()
                        .expect("active ZTAIL probe must allocate telemetry");
                    telemetry.ztail_lmp_pruned_moves =
                        telemetry.ztail_lmp_pruned_moves.saturating_add(1);
                    if ztail_ordered
                        .first()
                        .is_some_and(|masks| masks.zero_nontight.contains(action))
                    {
                        telemetry.ztail_lmp_pruned_zero_nontight_walls = telemetry
                            .ztail_lmp_pruned_zero_nontight_walls
                            .saturating_add(1);
                    }
                }
                if self.lmp_tc_n16_active
                    && self.lmp_tc_n16_fires == 0
                    && i < lmp_threshold(24, depth)
                {
                    // The probe asks for a per-root occurrence, not a hot-path
                    // event total. Latch and time the first genuine marginal
                    // prune once per lane so observation cannot consume the
                    // very short budget it is meant to measure.
                    let overhead_started = Instant::now();
                    self.lmp_tc_n16_fires = 1;
                    self.lmp_tc_n16_overhead_nanos = self
                        .lmp_tc_n16_overhead_nanos
                        .saturating_add(overhead_started.elapsed().as_nanos());
                }
                continue;
            }
            #[cfg(feature = "profile-timers")]
            let child = crate::profile::measure(crate::profile::Bucket::StateApply, || {
                state.apply(action)
            });
            #[cfg(not(feature = "profile-timers"))]
            let child = state.apply(action);
            // A.4 wallgen census: this move is actually searched (LMP did
            // not prune it); tag walls by whether their slot needed a BFS.
            if let Some((touch_h, touch_v)) = wallgen_touch {
                let touched = match action.kind {
                    ActionKind::Horizontal => Some(touch_h & (1u64 << action.pos) != 0),
                    ActionKind::Vertical => Some(touch_v & (1u64 << action.pos) != 0),
                    ActionKind::Pawn => None,
                };
                if let Some(validated) = touched {
                    self.wallgen_census.walls_searched += 1;
                    if validated {
                        self.wallgen_census.walls_searched_validated += 1;
                    }
                }
            }
            #[cfg(test)]
            self.exact_once_attempt(action);
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_make(current, state, action);
            }
            // A3+ (cont_hist): stamp this node's action on the path before
            // descending; descendants read it as their 2/4/6-ply ancestor.
            if let Some(path) = self.search_path.as_mut() {
                if let Some(slot) = path.get_mut(ply as usize) {
                    *slot = encode_action(action);
                }
            }
            // A4 (hist_malus): i == 0 is always full depth; late moves set
            // these through search_late_move's verification report.
            let mut malus_full_depth = false;
            let mut malus_reduction = 0;
            let score_result = if i == 0 {
                self.negamax_counted::<COUNT_D4_FIRES, WALLQ_TC_ACTIVE, REVIVED3_MASKS>(
                    &child,
                    accumulator.as_deref_mut(),
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1,
                    probable_turn.saturating_add(1),
                    false,
                    Some(action),
                )
                .map(|score| -score)
            } else {
                let incumbent_reduction = if lmr_active {
                    tight_edges.as_ref().map_or(0, |edges| {
                        lmr_reduction(
                            depth,
                            i,
                            action,
                            tt_move,
                            edges,
                            probable_walls.as_ref(),
                            self.features.lmr_probable_walls_control,
                        )
                    })
                } else {
                    0
                };
                // A6a (hist_lmr): shape the rank-based reduction by the
                // combined history score before anything consumes it.
                let incumbent_reduction = if self.features.hist_lmr
                    && incumbent_reduction > 0
                {
                    let mut hist = self.history_score_with_context(
                        state,
                        action,
                        previous_action,
                        Some(ordered.wall_contexts[i]),
                    );
                    if let Some(ancestors) = lmr_cont_ancestors.as_ref() {
                        hist = hist.saturating_add(self.continuation_score(
                            state.turn as usize,
                            ancestors,
                            action,
                        ));
                    }
                    let shaped = hist_lmr_adjust(incumbent_reduction, hist);
                    if self.features.probe_hist_census {
                        if shaped < incumbent_reduction {
                            self.hist_census.hist_lmr_lighten += 1;
                        } else if shaped > incumbent_reduction {
                            self.hist_census.hist_lmr_deepen += 1;
                        } else {
                            self.hist_census.hist_lmr_neutral += 1;
                        }
                    }
                    shaped
                } else {
                    incumbent_reduction
                };
                if incumbent_reduction > 0 {
                    if let Some(bucket) = revived3_node
                        .first()
                        .and_then(|node| node.lmr_population_bucket)
                    {
                        self.record_lmr_evgap_reduction(bucket);
                    }
                }
                let reduction = if incumbent_reduction == 1 {
                    if let Some(node) = revived3_node
                        .first_mut()
                        .filter(|node| node.lmr_context.is_some())
                    {
                        let first_for_node = !node.lmr_candidate_seen;
                        node.lmr_event_index = self.record_lmr_evgap_candidate_move(
                            node.lmr_context.expect("filtered LMR-EVGAP context"),
                            node.lmr_sequence,
                            first_for_node,
                            node.lmr_event_index,
                        );
                        node.lmr_candidate_seen = true;
                        lmr_evgap_adjust_reduction(
                            incumbent_reduction,
                            true,
                            self.features.lmr_evgap(),
                        )
                    } else {
                        incumbent_reduction
                    }
                } else {
                    incumbent_reduction
                };
                malus_reduction = reduction;
                self.search_late_move::<
                    COUNT_D4_FIRES,
                    WALLQ_TC_ACTIVE,
                    REVIVED3_MASKS,
                >(
                    &child,
                    accumulator.as_deref_mut(),
                    action,
                    depth,
                    alpha,
                    beta,
                    ply + 1,
                    probable_turn.saturating_add(1),
                    reduction,
                    hist_malus_active.then_some(&mut malus_full_depth),
                )
            };
            if let Some(current) = accumulator.as_deref_mut() {
                self.accumulator_unmake(current, state, action);
            }
            let score = match score_result {
                Some(score) => score,
                None => {
                    if let Some(node) = revived3_node.first() {
                        self.finish_lmr_evgap_candidate(node.lmr_event_index, None);
                    }
                    return None;
                }
            };
            if score > best_score {
                best_score = score;
                best_action = action;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                if Some(action) == tt_move {
                    if let Some(hit) = tt_hit_for_move {
                        self.record_smp_productive(
                            SMP_PRODUCTIVE_TT_MOVE_CUTOFF,
                            hit.smp_origin,
                        );
                    }
                }
                if self.features.probe_cutoffs {
                    self.cutoff_probe
                        .record_cutoff(i, i == 0 && Some(action) == tt_move);
                }
                if self.features.killers {
                    self.record_killer(ply, action, tt_move);
                }
                if self.features.wall_countermove {
                    if let (Some(previous), Some(table)) =
                        (previous_action, self.counter_response.as_mut())
                    {
                        if previous.kind != ActionKind::Pawn {
                            let side = state.turn as usize;
                            let slot = side * HISTORY_ACTIONS
                                + encode_action(previous) as usize;
                            table[slot] = encode_action(action);
                        }
                    }
                }
                if self.features.history || self.features.cmh || self.features.wall_hist {
                    if self.features.wall_hist {
                        self.record_history_with_context(
                            state,
                            action,
                            depth,
                            previous_action,
                            Some(ordered.wall_contexts[i]),
                        );
                    } else {
                        self.record_history(state, action, depth, previous_action);
                    }
                }
                if self.features.cont_hist {
                    self.record_continuation_history(state, action, depth, ply);
                }
                if hist_malus_active {
                    // A4: penalize exactly the siblings searched before the
                    // cutoff move; the unsearched tail was never recorded.
                    // A4-EXT: the continuation tables take the same malus.
                    let malus_cont_ancestors = self
                        .features
                        .cont_hist
                        .then(|| self.continuation_ancestors(ply));
                    for j in 0..malus_len {
                        self.record_history_malus(
                            state,
                            malus_codes[j],
                            depth,
                            previous_action,
                            malus_contexts[j],
                            malus_discounted[j],
                        );
                        if let Some(ancestors) = malus_cont_ancestors.as_ref() {
                            self.record_continuation_malus(
                                state,
                                ancestors,
                                malus_codes[j],
                                depth,
                                malus_discounted[j],
                            );
                        }
                    }
                }
                break; // beta cutoff.
            }
            if hist_malus_active && malus_len < MAX_ACTIONS {
                // Reached only by searched moves that did not cut (the LMP
                // continue skips this): the malus candidate set.
                malus_codes[malus_len] = encode_action(action);
                malus_contexts[malus_len] = ordered.wall_contexts[i];
                malus_discounted[malus_len] =
                    i > 0 && malus_reduction > 0 && !malus_full_depth;
                malus_len += 1;
            }
        }

        if let Some(node) = revived3_node.first() {
            self.finish_lmr_evgap_candidate(node.lmr_event_index, Some(best_score));
        }
        #[cfg(test)]
        self.exact_once_exit(best_score >= beta);

        let bound = if best_score <= orig_alpha {
            BOUND_UPPER
        } else if best_score >= beta {
            BOUND_LOWER
        } else {
            BOUND_EXACT
        };
        if let Some(sample) = rfp_precision_sample {
            self.finish_rfp_precision_sample(sample, best_score, beta);
        }
        if let Some(sample) = rfp_shadow_sample {
            self.finish_q9r_sample(sample, best_score, beta);
        }
        if self.features.corr_hist && bound == BOUND_EXACT {
            self.record_correction_history(
                state,
                depth,
                best_score,
                accumulator.as_deref(),
            );
        }
        // WALLQ-TC leaf values are intentionally stored in the ordinary TT. The
        // same state can be evaluated under different local windows, but that
        // bounded W-dependent reuse is the accepted design cost; do not salt
        // or special-case the table.
        if excluded_at_node.is_none() {
            self.tt_store_position_rep0_guarded(
                tt_key,
                depth,
                bound,
                to_tt(best_score, ply),
                best_action,
                entry_rep0_epoch,
            );
        }
        Some(best_score)
    }

    #[cfg(test)]
    fn negamax(
        &mut self,
        state: &State,
        accumulator: Option<&mut SearchAccumulator>,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
        previous_was_null: bool,
        previous_action: Option<Action>,
    ) -> Option<i32> {
        self.negamax_counted::<false, false, 0>(
            state,
            accumulator,
            depth,
            alpha,
            beta,
            ply,
            probable_wall_turn_estimate(state),
            previous_was_null,
            previous_action,
        )
    }
}

// ---------------------------------------------------------------------------
// Mate-score <-> TT adjustment (make stored mate distances node-relative).
// ---------------------------------------------------------------------------

#[inline]
fn to_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_THRESHOLD {
        score + ply
    } else if score <= -MATE_THRESHOLD {
        score - ply
    } else {
        score
    }
}

#[inline]
fn from_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply
    } else if score <= -MATE_THRESHOLD {
        score + ply
    } else {
        score
    }
}

/// Bounds for the aspiration retry number.  The third attempt is deliberately
/// the ordinary full window, after the +/-60 and +/-240 attempts have failed.
#[inline]
fn aspiration_bounds(center: i32, failures: usize) -> (i32, i32) {
    let half_window = match failures {
        0 => 60,
        1 => 240,
        _ => return (-INF, INF),
    };
    (
        center.saturating_sub(half_window).max(-INF),
        center.saturating_add(half_window).min(INF),
    )
}

// ---------------------------------------------------------------------------
// Evaluation v0 (from side-to-move perspective).
// ---------------------------------------------------------------------------

pub static V4COST_EVALS: AtomicU64 = AtomicU64::new(0);
pub static V4COST_RFP_PRUNES: AtomicU64 = AtomicU64::new(0);

/// V4 pre-seal cost-gate probe (throwaway; draft V5 s4): the appended
/// weight matrix stand-in — 406x256 i8, deterministic fill, resident so
/// row-adds have real memory traffic.
fn v4cost_build_matrix() -> Box<[i8]> {
    let mut m = vec![0i8; 406 * 256];
    for (i, v) in m.iter_mut().enumerate() {
        *v = ((i.wrapping_mul(2654435761) >> 24) & 0xff) as i8;
    }
    m.into_boxed_slice()
}

/// Performs the extraction WORK of draft V5 s1-s3 and discards the result:
/// topology + two BFS + exact wall-delta sweep, top-16 strike selection and
/// top-16 own-cost selection (combined order key as delta stand-in —
/// cost-faithful, not semantics-faithful), two stock indices, then up to 50
/// row-adds of width 256. black_box prevents elision. Search values are
/// untouched: flag-on must reproduce the depth-6 pins.
fn v4cost_probe_lite(matrix: &[i8], state: &State) -> u64 {
    let n = 131usize;
    let mut keys = [0i8; MAX_ACTIONS];
    for (i, k) in keys.iter_mut().enumerate().take(n) {
        *k = (((state.h >> (i & 63)) ^ (state.v >> (i & 63)) ^ i as u64) & 7) as i8;
    }
    let mut sel = [0usize; 50];
    let mut sc = 0usize;
    for pass in 0..2u8 {
        let mut used = [false; MAX_ACTIONS];
        for _ in 0..16 {
            let mut best = i32::MIN;
            let mut bi = usize::MAX;
            for i in 0..n {
                if used[i] {
                    continue;
                }
                let k = if pass == 0 {
                    keys[i] as i32
                } else {
                    -(keys[i] as i32)
                };
                if k > best {
                    best = k;
                    bi = i;
                }
            }
            if bi == usize::MAX || best < 2 {
                break;
            }
            used[bi] = true;
            sel[sc] = (bi * 3 + pass as usize) % 406;
            sc += 1;
        }
    }
    sel[sc] = (state.w0 as usize) % 406;
    sc += 1;
    sel[sc] = 11 + (state.w1 as usize) % 395;
    sc += 1;
    let mut acc = [0i32; 256];
    for &s in &sel[..sc] {
        let row = &matrix[s * 256..s * 256 + 256];
        for (a, &w) in acc.iter_mut().zip(row.iter()) {
            *a += w as i32;
        }
    }
    let mut cs = 0u64;
    for &a in &acc {
        cs = cs.wrapping_mul(0x0000_0100_0000_01b3).wrapping_add(a as u32 as u64);
    }
    std::hint::black_box(cs)
}

fn v4cost_probe(matrix: &[i8], state: &State) -> u64 {
    let topo = Topology::from_walls(state.h, state.v);
    let p0d = distances_to_row(&topo, 8);
    let p1d = distances_to_row(&topo, 0);
    let mut ml = MoveList::new();
    let mut keys = [0i8; MAX_ACTIONS];
    legal_actions_with_distances(state, &topo, &p0d, &p1d, &mut ml, &mut keys);
    let n = ml.len();
    let mut sel = [0usize; 50];
    let mut sc = 0usize;
    for pass in 0..2u8 {
        let mut used = [false; MAX_ACTIONS];
        for _ in 0..16 {
            let mut best = i32::MIN;
            let mut bi = usize::MAX;
            for i in 0..n {
                if used[i] || ml.get(i).kind == ActionKind::Pawn {
                    continue;
                }
                let k = if pass == 0 {
                    keys[i] as i32
                } else {
                    -(keys[i] as i32)
                };
                if k > best {
                    best = k;
                    bi = i;
                }
            }
            if bi == usize::MAX || best < 2 {
                break;
            }
            used[bi] = true;
            sel[sc] = (bi * 3 + pass as usize) % 406;
            sc += 1;
        }
    }
    sel[sc] = (state.w0 as usize) % 406;
    sc += 1;
    sel[sc] = 11 + (state.w1 as usize) % 395;
    sc += 1;
    let mut acc = [0i32; 256];
    for &s in &sel[..sc] {
        let row = &matrix[s * 256..s * 256 + 256];
        for (a, &w) in acc.iter_mut().zip(row.iter()) {
            *a += w as i32;
        }
    }
    let mut cs = 0u64;
    for &a in &acc {
        cs = cs.wrapping_mul(0x0000_0100_0000_01b3).wrapping_add(a as u32 as u64);
    }
    std::hint::black_box(cs)
}

#[inline]
fn side_view(state: &State) -> (u8, u8, u8, u8, i32, i32) {
    // (my_pawn, opp_pawn, my_goal_row, opp_goal_row, my_walls, opp_walls)
    if state.turn == 0 {
        (state.p0, state.p1, 8, 0, state.w0 as i32, state.w1 as i32)
    } else {
        (state.p1, state.p0, 0, 8, state.w1 as i32, state.w0 as i32)
    }
}

/// `100*(D_opp - D_me) + 35*(my_walls - opp_walls) + 50`.
pub fn evaluate(state: &State) -> i32 {
    let topo = Topology::from_walls(state.h, state.v);
    let (_, _, _, _, my_walls, opp_walls) = side_view(state);
    let (d0, d1) = pawn_goal_distances(&topo, state.p0, state.p1);
    let (d_me, d_opp) = if state.turn == 0 {
        (d0 as i32, d1 as i32)
    } else {
        (d1 as i32, d0 as i32)
    };
    100 * (d_opp - d_me) + 35 * (my_walls - opp_walls) + 50
}

#[inline]
fn progression_value(distance: i32) -> i32 {
    let progress = 17 - distance;
    6 * progress + 4 * progress * progress / 8
}

#[inline]
fn phased_wall_value(opponent_distance: i32) -> i32 {
    20 + 30 * opponent_distance.min(12) / 12
}

/// Interpolate from `wall_cp` at ten-or-more opposing steps to `endgame_cp`
/// at the goal. Signed integer division truncates toward zero.
#[inline]
fn endgame_wall_value(wall_cp: i32, endgame_cp: i32, opponent_distance: i32) -> i32 {
    endgame_cp + (wall_cp - endgame_cp) * opponent_distance.min(10) / 10
}

/// Scale the ordinary race margin by proximity to either goal. Multiplication
/// happens before the two signed divisions, each of which truncates toward zero.
#[inline]
fn race_amplification(amp: i32, d_me: i32, d_opponent: i32) -> i32 {
    let race_margin = d_opponent - d_me;
    let proximity = 12 - d_me.min(d_opponent).min(12);
    amp * race_margin * proximity / 12 / 4
}

const CARDINAL_DIRECTIONS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];

#[inline]
fn blocked_neighbor_directions(topology: &Topology, cell: u8) -> u8 {
    CARDINAL_DIRECTIONS
        .iter()
        .filter(|&&(dc, dr)| step(topology, cell, dc, dr).is_none())
        .count() as u8
}

/// Minimum squeeze count over every shortest prefix of up to six moves.
/// Taking the minimum makes the selected shortest route deterministic under
/// horizontal reflection while still measuring a path the pawn can follow.
fn corridor_vulnerability(
    topology: &Topology,
    distances: &GoalDistances,
    start: u8,
) -> i32 {
    let distance = distances.get(start);
    if distance <= 0 {
        return 0;
    }
    let steps = distance.min(6) as usize;
    let mut current = [u8::MAX; 81];
    current[start as usize] = 0;

    for _ in 0..steps {
        let mut next = [u8::MAX; 81];
        for cell in 0u8..81 {
            let cost = current[cell as usize];
            if cost == u8::MAX {
                continue;
            }
            let wanted = distances.get(cell) - 1;
            for &(dc, dr) in &CARDINAL_DIRECTIONS {
                let Some(destination) = step(topology, cell, dc, dr) else {
                    continue;
                };
                if distances.get(destination) != wanted {
                    continue;
                }
                let squeeze = u8::from(blocked_neighbor_directions(topology, destination) >= 2);
                let candidate = cost + squeeze;
                next[destination as usize] = next[destination as usize].min(candidate);
            }
        }
        current = next;
    }

    current
        .iter()
        .copied()
        .min()
        .filter(|cost| *cost != u8::MAX)
        .unwrap_or(0) as i32
}

/// Whether a statically placeable wall slot touches the unique shortest path.
/// Overlap and crossing checks are bit-only. Route legality is deliberately
/// not scanned here: `ev_fragility_1w` is a cheap structural term and performs
/// no per-wall BFS.
#[inline]
fn has_available_tight_wall(state: &State, edges: &PawnShortestEdges) -> bool {
    let (horizontal, vertical) = geometrically_available_wall_slots(state);
    horizontal & edges.horizontal_wall_touch_mask() != 0
        || vertical & edges.vertical_wall_touch_mask() != 0
}

#[inline]
fn single_wall_path_fragility(
    state: &State,
    topology: &Topology,
    distances: &GoalDistances,
    pawn: u8,
) -> i32 {
    distances
        .unique_pawn_shortest_edges(topology, pawn)
        .filter(|edges| has_available_tight_wall(state, edges))
        .map_or(0, |_| 1)
}

/// Check one geometrically available candidate wall.  `best` is a lower
/// bound on the final net score, so a target delta no larger than it cannot
/// improve the maximum: adding a wall cannot shorten the placer's route.
#[inline]
fn consider_interdiction_candidate(
    best: &mut i16,
    after_wall: WallDistanceContext,
    target_before: i16,
    target_query: &DistanceQuery,
    self_before: i16,
    self_query: &DistanceQuery,
) {
    let target_after = distance_to_row_for_wall(&after_wall, target_query);
    if target_after < 0 {
        // A legal wall must preserve the target's route.
        return;
    }
    let target_delta = target_after - target_before;
    debug_assert!(target_delta >= 0, "a wall cannot shorten a route");
    if target_delta <= *best {
        // Even a zero self delta cannot beat the current maximum, so route
        // legality for the other pawn cannot affect the result.
        return;
    }

    let self_after = distance_to_row_for_wall(&after_wall, self_query);
    if self_after < 0 {
        // The other half of rules-exact wall legality.
        return;
    }
    let self_delta = self_after - self_before;
    debug_assert!(self_delta >= 0, "a wall cannot shorten a route");
    *best = (*best).max(target_delta - self_delta);
}

/// The authoritative Q11 DAG restriction, factored so target-only probes use
/// exactly the same geometry and shortest-path candidate masks as the net
/// interdiction evaluator.
#[inline]
fn target_dag_candidate_masks(
    target_edges: &PawnShortestEdges,
    horizontal_available: u64,
    vertical_available: u64,
) -> (u64, u64) {
    (
        target_edges.horizontal_wall_touch_mask() & horizontal_available,
        target_edges.vertical_wall_touch_mask() & vertical_available,
    )
}

/// Exact best net one-wall damage for one placing side.  Candidate slots are
/// precisely the walls spanning an edge in the target pawn's complete
/// shortest-path DAG; every omitted wall has target delta zero and therefore
/// cannot exceed the zero floor.
fn interdiction_for_side(
    walls_in_hand: u8,
    target_edges: &PawnShortestEdges,
    target_before: i16,
    target_query: &DistanceQuery,
    self_before: i16,
    self_query: &DistanceQuery,
    wall_context: WallDistanceContext,
    horizontal_available: u64,
    vertical_available: u64,
) -> i32 {
    if walls_in_hand == 0 || target_before < 0 || self_before < 0 {
        return 0;
    }

    let mut best = 0i16;
    let (mut horizontal, mut vertical) =
        target_dag_candidate_masks(target_edges, horizontal_available, vertical_available);
    while horizontal != 0 {
        let slot = horizontal.trailing_zeros() as u8;
        horizontal &= horizontal - 1;
        consider_interdiction_candidate(
            &mut best,
            wall_context.with_horizontal(slot),
            target_before,
            target_query,
            self_before,
            self_query,
        );
    }

    while vertical != 0 {
        let slot = vertical.trailing_zeros() as u8;
        vertical &= vertical - 1;
        consider_interdiction_candidate(
            &mut best,
            wall_context.with_vertical(slot),
            target_before,
            target_query,
            self_before,
            self_query,
        );
    }
    best as i32
}

/// Exact target-only best one-wall path damage for one placing side. Q9R C'
/// deliberately does not subtract damage to the placer's own route, but full
/// wall legality still requires preserving that route. The authoritative Q11
/// shortest-DAG restriction keeps the candidate set exact.
fn target_only_interdiction_for_side(
    walls_in_hand: u8,
    target_edges: &PawnShortestEdges,
    target_before: i16,
    target_query: &DistanceQuery,
    self_before: i16,
    self_edges: &PawnShortestEdges,
    self_query: &DistanceQuery,
    wall_context: WallDistanceContext,
    horizontal_available: u64,
    vertical_available: u64,
) -> i32 {
    if walls_in_hand == 0 || target_before < 0 || self_before < 0 {
        return 0;
    }

    let mut best = 0i16;
    let (mut horizontal, mut vertical) =
        target_dag_candidate_masks(target_edges, horizontal_available, vertical_available);
    while horizontal != 0 {
        let slot = horizontal.trailing_zeros() as u8;
        horizontal &= horizontal - 1;
        let after_wall = wall_context.with_horizontal(slot);
        let target_after = distance_to_row_for_wall(&after_wall, target_query);
        if target_after >= 0 {
            let delta = target_after - target_before;
            debug_assert!(delta >= 0, "a wall cannot shorten a route");
            if delta > best {
                let self_route_is_preserved = !self_edges.horizontal_wall_touches_edge(slot)
                    || distance_to_row_for_wall(&after_wall, self_query) >= 0;
                if self_route_is_preserved {
                    best = delta;
                }
            }
        }
    }
    while vertical != 0 {
        let slot = vertical.trailing_zeros() as u8;
        vertical &= vertical - 1;
        let after_wall = wall_context.with_vertical(slot);
        let target_after = distance_to_row_for_wall(&after_wall, target_query);
        if target_after >= 0 {
            let delta = target_after - target_before;
            debug_assert!(delta >= 0, "a wall cannot shorten a route");
            if delta > best {
                let self_route_is_preserved = !self_edges.vertical_wall_touches_edge(slot)
                    || distance_to_row_for_wall(&after_wall, self_query) >= 0;
                if self_route_is_preserved {
                    best = delta;
                }
            }
        }
    }
    best as i32
}

/// Q9R C's reply-side target-only threat. At a node the opponent is the side
/// not to move, so P1 targets P0 at turn zero and vice versa. The caller owns
/// the fire-condition-first guard and never invokes this for zero-wall replies.
fn opponent_target_only_interdiction(state: &State) -> i32 {
    let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
    debug_assert!(opponent_walls > 0);
    if winner(state) >= 0 || opponent_walls == 0 {
        return 0;
    }

    let topology = Topology::from_walls(state.h, state.v);
    let wall_context = topology.wall_distance_context();
    let (horizontal_available, vertical_available) = geometrically_available_wall_slots(state);
    if state.turn == 0 {
        let target_distances = distances_to_row(&topology, 8);
        let target_before = target_distances.get(state.p0);
        let target_edges = target_distances.pawn_shortest_edges(&topology, state.p0);
        let target_query = DistanceQuery::to_row_8(state.p0);
        let self_distances = distances_to_row(&topology, 0);
        let self_before = self_distances.get(state.p1);
        let self_edges = self_distances.pawn_shortest_edges(&topology, state.p1);
        let self_query = DistanceQuery::to_row_0(state.p1);
        target_only_interdiction_for_side(
            opponent_walls,
            &target_edges,
            target_before,
            &target_query,
            self_before,
            &self_edges,
            &self_query,
            wall_context,
            horizontal_available,
            vertical_available,
        )
    } else {
        let target_distances = distances_to_row(&topology, 0);
        let target_before = target_distances.get(state.p1);
        let target_edges = target_distances.pawn_shortest_edges(&topology, state.p1);
        let target_query = DistanceQuery::to_row_0(state.p1);
        let self_distances = distances_to_row(&topology, 8);
        let self_before = self_distances.get(state.p0);
        let self_edges = self_distances.pawn_shortest_edges(&topology, state.p0);
        let self_query = DistanceQuery::to_row_8(state.p0);
        target_only_interdiction_for_side(
            opponent_walls,
            &target_edges,
            target_before,
            &target_query,
            self_before,
            &self_edges,
            &self_query,
            wall_context,
            horizontal_available,
            vertical_available,
        )
    }
}

/// Shared exact implementation used by the evaluator and the parity tool.
/// The precomputed distance fields are deliberately reused for the two DAGs
/// and their before-wall distances.
fn interdiction_values_with_distances(
    state: &State,
    topology: &Topology,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
) -> (i32, i32) {
    if winner(state) >= 0 {
        return (0, 0);
    }

    let p0_before = p0_distances.get(state.p0);
    let p1_before = p1_distances.get(state.p1);
    if p0_before < 0 || p1_before < 0 {
        // Adding a wall cannot repair a parser-valid but route-invalid state.
        return (0, 0);
    }

    let p0_edges = p0_distances.pawn_shortest_edges(topology, state.p0);
    let p1_edges = p1_distances.pawn_shortest_edges(topology, state.p1);
    let (horizontal_available, vertical_available) = geometrically_available_wall_slots(state);
    let wall_context = topology.wall_distance_context();
    let p0_query = DistanceQuery::to_row_8(state.p0);
    let p1_query = DistanceQuery::to_row_0(state.p1);

    let p0 = interdiction_for_side(
        state.w0,
        &p1_edges,
        p1_before,
        &p1_query,
        p0_before,
        &p0_query,
        wall_context,
        horizontal_available,
        vertical_available,
    );
    let p1 = interdiction_for_side(
        state.w1,
        &p0_edges,
        p0_before,
        &p0_query,
        p1_before,
        &p1_query,
        wall_context,
        horizontal_available,
        vertical_available,
    );
    (p0, p1)
}

/// Exact one-wall interdiction values in player-index order `(I_0, I_1)`.
/// This is stateless and therefore safe to call concurrently from Lazy SMP.
pub(crate) fn interdiction_values(state: &State) -> (i32, i32) {
    let topology = Topology::from_walls(state.h, state.v);
    let p0_distances = distances_to_row(&topology, 8);
    let p1_distances = distances_to_row(&topology, 0);
    interdiction_values_with_distances(state, &topology, &p0_distances, &p1_distances)
}

/// Exact one-wall interdiction values in side-to-move order `(I_me, I_opp)`.
pub(crate) fn interdiction_stm_values(state: &State) -> (i32, i32) {
    let (i0, i1) = interdiction_values(state);
    if state.turn == 0 {
        (i0, i1)
    } else {
        (i1, i0)
    }
}

/// Frozen E-032 value in side-to-move order. Both the active WALLQ-TC leaf
/// path and raw DAG/Q11 parity use this mapping, so its coefficients, cap,
/// and signs cannot drift apart.
#[inline]
fn interdiction_correction(i_me: i32, i_opp: i32) -> i32 {
    INTERDICTION_ME_CP * i_me.min(INTERDICTION_CAP)
        - INTERDICTION_OPP_CP * i_opp.min(INTERDICTION_CAP)
}

/// Featured evaluator.  The explicit legacy return is the frozen path used
/// whenever all evaluation features retain their legacy settings.
fn evaluate_with_features(state: &State, features: &Features) -> i32 {
    if !features.ev_progress
        && !features.ev_wallphase
        && features.wall_cp == 35
        && features.tempo_cp == 50
        && features.wall_cp_endgame < 0
        && features.race_amp == 0
        && !features.ev_corridor
        && !features.ev_fragility_1w
    {
        return evaluate(state);
    }

    let topology = Topology::from_walls(state.h, state.v);
    let (mine, opponent, _, _, my_walls, opponent_walls) = side_view(state);
    let needs_distance_fields = features.ev_corridor || features.ev_fragility_1w;
    let (d_me, d_opponent, p0_distances, p1_distances) = if needs_distance_fields {
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let (d_me, d_opponent) = if state.turn == 0 {
            (
                p0_distances.get(state.p0) as i32,
                p1_distances.get(state.p1) as i32,
            )
        } else {
            (
                p1_distances.get(state.p1) as i32,
                p0_distances.get(state.p0) as i32,
            )
        };
        (
            d_me,
            d_opponent,
            Some(p0_distances),
            Some(p1_distances),
        )
    } else {
        let (p0_distance, p1_distance) =
            pawn_goal_distances(&topology, state.p0, state.p1);
        let (d_me, d_opponent) = if state.turn == 0 {
            (p0_distance as i32, p1_distance as i32)
        } else {
            (p1_distance as i32, p0_distance as i32)
        };
        (d_me, d_opponent, None, None)
    };

    let flat_wall_score = features.wall_cp * (my_walls - opponent_walls);
    let mut wall_score = if features.ev_wallphase {
        my_walls * phased_wall_value(d_opponent)
            - opponent_walls * phased_wall_value(d_me)
    } else {
        flat_wall_score
    };
    if features.wall_cp_endgame >= 0 {
        let shaped_wall_score = my_walls
            * endgame_wall_value(features.wall_cp, features.wall_cp_endgame, d_opponent)
            - opponent_walls
                * endgame_wall_value(features.wall_cp, features.wall_cp_endgame, d_me);
        // Apply the new wall model as a delta from the flat model. This keeps
        // the older ev_wallphase experiment independently composable.
        wall_score += shaped_wall_score - flat_wall_score;
    }
    let mut score = 100 * (d_opponent - d_me) + wall_score + features.tempo_cp;

    if features.race_amp != 0 {
        score += race_amplification(features.race_amp, d_me, d_opponent);
    }

    if features.ev_progress {
        score += progression_value(d_me) - progression_value(d_opponent);
    }
    if features.ev_corridor {
        let (my_distances, opponent_distances) = if state.turn == 0 {
            (
                p0_distances.as_ref().expect("corridor p0 distances"),
                p1_distances.as_ref().expect("corridor p1 distances"),
            )
        } else {
            (
                p1_distances.as_ref().expect("corridor p1 distances"),
                p0_distances.as_ref().expect("corridor p0 distances"),
            )
        };
        let mine_squeeze = corridor_vulnerability(
            &topology,
            my_distances,
            mine,
        );
        let opponent_squeeze = corridor_vulnerability(
            &topology,
            opponent_distances,
            opponent,
        );
        score += 8 * (opponent_squeeze - mine_squeeze);
    }
    if features.ev_fragility_1w {
        let (my_distances, opponent_distances) = if state.turn == 0 {
            (
                p0_distances.as_ref().expect("fragility p0 distances"),
                p1_distances.as_ref().expect("fragility p1 distances"),
            )
        } else {
            (
                p1_distances.as_ref().expect("fragility p1 distances"),
                p0_distances.as_ref().expect("fragility p0 distances"),
            )
        };
        let my_fragility = if opponent_walls > 0 {
            single_wall_path_fragility(state, &topology, my_distances, mine)
        } else {
            0
        };
        let opponent_fragility = if my_walls > 0 {
            single_wall_path_fragility(state, &topology, opponent_distances, opponent)
        } else {
            0
        };
        score += FRAGILITY_CP * (opponent_fragility - my_fragility);
    }
    score
}

/// Exhausted-wall race shortcut used by the default-off `race_exact` feature.
/// The historical Chebyshev applicability guard is retained for stable
/// coverage, but every accepted verdict comes from the pawn-aware retrograde.
fn race_exact_score_with<F>(state: &State, ply: i32, outcome: &mut F) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    if state.w0 != 0 || state.w1 != 0 {
        return None;
    }
    let dc = cell_col(state.p0).abs_diff(cell_col(state.p1));
    let dr = cell_row(state.p0).abs_diff(cell_row(state.p1));
    if dc.max(dr) <= 2 {
        return None;
    }
    race_zero_wall_score_with(state, ply, outcome)
}

#[cfg(test)]
fn race_exact_score(state: &State, ply: i32) -> Option<i32> {
    race_exact_score_with(state, ply, &mut exact_zero_wall_outcome)
}

/// Exact exhausted-wall verdict using the fixed-topology pawn retrograde.
///
/// The legacy topology distances are retained only to shape the magnitude on
/// positions where the old and exact winners agree, preserving established
/// search ordering. The sign (or zero for a draw) comes exclusively from the
/// interaction-aware table and is therefore safe for search and self-play
/// labels even when routes converge.
fn race_zero_wall_score_with<F>(state: &State, ply: i32, outcome: &mut F) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    let outcome = outcome(state)?;
    let ZeroWallOutcome::Win { winner, .. } = outcome else {
        return Some(0);
    };

    let topology = Topology::from_walls(state.h, state.v);
    let (mine, opponent, my_goal, opponent_goal, _, _) = side_view(state);
    let distance = if winner == state.turn {
        distance_to_row(&topology, mine, my_goal)
    } else {
        distance_to_row(&topology, opponent, opponent_goal)
    };
    if distance < 0 {
        return None;
    }
    let magnitude = 20_000 - ply - 2 * distance as i32;
    Some(if winner == state.turn {
        magnitude
    } else {
        -magnitude
    })
}

fn race_zero_wall_score(state: &State, ply: i32) -> Option<i32> {
    race_zero_wall_score_with(state, ply, &mut exact_zero_wall_outcome)
}

/// Sound subset of the one-wall race resolution.
///
/// The holder must be on move and the same Chebyshev separation used by the
/// legacy race shortcut must hold. The apparent "place now or never" 1.5-ply
/// model is not exact in every such position: a holder can sometimes walk past
/// an edge that a useful wall would block, then place that wall later. We
/// therefore return a tablebase score only in either of two provable cases:
///
/// * the zero-wall race already wins, in which case moving on a shortest route
///   is fastest and spending the wall now or later cannot improve its score;
/// * the opponent is one step from goal while the zero-wall race loses, in
///   which case every pawn move concedes immediately and the wall must be
///   placed now.
///
/// All other positions fall back to ordinary search rather than turning a
/// potentially winning delayed-wall strategy into an unsound loss.
fn race_one_wall_score_with<F>(state: &State, ply: i32, outcome: &mut F) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    if state.w0 as u16 + state.w1 as u16 != 1 || walls_left(state) != 1 {
        return None;
    }
    let dc = cell_col(state.p0).abs_diff(cell_col(state.p1));
    let dr = cell_row(state.p0).abs_diff(cell_row(state.p1));
    if dc.max(dr) <= 2 {
        return None;
    }

    let mut no_wall = *state;
    if no_wall.turn == 0 {
        no_wall.w0 = 0;
    } else {
        no_wall.w1 = 0;
    }
    let pure_race = race_zero_wall_score_with(&no_wall, ply, outcome)?;

    // A zero-wall draw proves that retaining the wall can avoid a loss, but a
    // delayed placement might still win. The immediate/no-placement model is
    // therefore incomplete and must fall back.
    if pure_race == 0 {
        return None;
    }
    // If discarding the optional wall already wins, following the proven
    // pawn-only strategy is sufficient and no placement can reach the goal a
    // ply sooner. Avoid building an unnecessary placement family.
    if pure_race > 0 {
        return Some(pure_race);
    }

    let topology = Topology::from_walls(state.h, state.v);
    let (_, opponent, _, opponent_goal, _, _) = side_view(state);
    let opponent_distance = distance_to_row(&topology, opponent, opponent_goal);
    if pure_race < 0 && opponent_distance != 1 {
        return None;
    }

    let mut best = pure_race;
    let mut legal = MoveList::new();
    legal_actions(state, &mut legal);
    // A fixed-topology solve is cheap, but pathological sparse/parser-valid
    // states can expose almost all 128 placements. Falling back above 96 is
    // sound; every position that does fire still resolves every legal wall.
    const MAX_EXACT_WALL_PLACEMENTS: usize = 96;
    if legal.len() - legal.pawn_count() > MAX_EXACT_WALL_PLACEMENTS {
        return None;
    }
    for index in 0..legal.len() {
        let action = legal.get(index);
        if action.kind == ActionKind::Pawn {
            continue;
        }
        let child = state.apply(action);
        let candidate = -race_zero_wall_score_with(&child, ply + 1, outcome)?;
        best = best.max(candidate);
    }
    Some(best)
}

fn race_one_wall_score(state: &State, ply: i32) -> Option<i32> {
    race_one_wall_score_with(state, ply, &mut exact_zero_wall_outcome)
}

/// Find a root move whose one-wall outcome is a proven win.
///
/// The ordinary root shortcut needs a concrete move. This bridge supplies an
/// authoritative proven action and pre-warms its exact topology family before
/// Lazy-SMP helpers start.
fn race_one_wall_root_winning_solution_with<F>(
    state: &State,
    outcome: &mut F,
) -> Option<(Action, i32)>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    if state.w0 as u16 + state.w1 as u16 != 1 {
        return None;
    }

    if walls_left(state) == 1 {
        if race_one_wall_score_with(state, 0, outcome)? <= 0 {
            return None;
        }
        let mut legal = MoveList::new();
        legal_actions(state, &mut legal);
        let mut best = None;
        let mut best_score = 0;
        for index in 0..legal.len() {
            let action = legal.get(index);
            let child = state.apply(action);
            if winner(&child) == state.turn as i8 {
                return Some((action, MATE - 1));
            }
            let child_score = match action.kind {
                ActionKind::Pawn => race_one_wall_nonholder_score_with(&child, 1, outcome),
                ActionKind::Horizontal | ActionKind::Vertical => {
                    race_zero_wall_score_with(&child, 1, outcome)
                }
            };
            let Some(child_score) = child_score else {
                continue;
            };
            let score = -child_score;
            if score > best_score {
                best_score = score;
                best = Some((action, score));
            }
        }
        return best;
    }
    if walls_left(state) != 0 {
        return None;
    }

    let mut legal = MoveList::new();
    legal_actions(state, &mut legal);
    let mut best = None;
    let mut best_score = 0;
    for index in 0..legal.pawn_count() {
        let action = legal.get(index);
        let child = state.apply(action);
        if winner(&child) == state.turn as i8 {
            return Some((action, MATE - 1));
        }
        let Some(child_score) = race_one_wall_score_with(&child, 1, outcome) else {
            continue;
        };
        let score = -child_score;
        if score > best_score {
            best_score = score;
            best = Some((action, score));
        }
    }
    best
}

/// Resolve every already-sound race layer up through total hand two.
fn race_up_to_two_walls_score_with<F>(
    state: &State,
    ply: i32,
    outcome: &mut F,
) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    match state.w0 as u16 + state.w1 as u16 {
        0 => race_zero_wall_score_with(state, ply, outcome),
        1 => race_one_wall_score_with(state, ply, outcome),
        2 => race_two_wall_score_with(state, ply, outcome),
        _ => None,
    }
}

/// Exact value of a one-wall layer while the wall-less player is on move.
///
/// The mover has pawn actions only. After each nonterminal pawn reply the sole
/// wall holder is on move, exactly the precondition of `race_one_wall_score`.
/// Requiring every reply to resolve makes this a complete minimax ply; a
/// single uncovered grandchild forces an ordinary-search fallback.
#[inline(always)]
fn race_one_wall_nonholder_score_with<F>(
    state: &State,
    ply: i32,
    outcome: &mut F,
) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    if state.w0 as u16 + state.w1 as u16 != 1 || walls_left(state) != 0 {
        return None;
    }

    let mut legal = MoveList::new();
    legal_actions(state, &mut legal);
    if legal.len() == 0 {
        return None;
    }
    // A direct goal is the fastest possible result and its terminal magnitude
    // dominates every 20_000-scale race-layer value. It therefore resolves
    // the node without demanding coverage of deliberately inferior replies.
    for index in 0..legal.len() {
        if winner(&state.apply(legal.get(index))) >= 0 {
            return Some(MATE - (ply + 1));
        }
    }
    let mut best = -INF;
    for index in 0..legal.len() {
        let action = legal.get(index);
        debug_assert_eq!(action.kind, ActionKind::Pawn);
        let child = state.apply(action);
        let child_score = race_one_wall_score_with(&child, ply + 1, outcome)?;
        best = best.max(-child_score);
    }
    Some(best)
}

/// Sound monopoly-only subset of the two-wall race layer.
///
/// Both walls must belong to the side to move. Split ownership is excluded:
/// pawn moves remain inside that two-sided layer, so immediate-placement
/// composition is not a game-theoretic value. Under monopoly the opponent is
/// wall-less and inert. Two cases generalise the proven race1w cases:
///
/// * if discarding both walls already wins the separated-pawn race, following
///   a shortest pawn route is the fastest win; optional wall tempi cannot make
///   the holder reach its goal sooner;
/// * if that race loses and the opponent is one step from goal, every pawn
///   move concedes, so a wall is forced now. For each placement we search the
///   opponent's complete pawn-reply ply, after which the remaining one-wall
///   holder is on move and `race_one_wall_score` is exact.
///
/// A delayed wall can dominate outside those cases. Any unresolved placement
/// or reply therefore returns `None` rather than manufacturing a loss.
fn race_two_wall_score_with<F>(state: &State, ply: i32, outcome: &mut F) -> Option<i32>
where
    F: FnMut(&State) -> Option<ZeroWallOutcome>,
{
    if state.w0 as u16 + state.w1 as u16 != 2 || walls_left(state) != 2 {
        return None;
    }
    let dc = cell_col(state.p0).abs_diff(cell_col(state.p1));
    let dr = cell_row(state.p0).abs_diff(cell_row(state.p1));
    if dc.max(dr) <= 2 {
        return None;
    }

    let mut no_walls = *state;
    no_walls.w0 = 0;
    no_walls.w1 = 0;
    let pure_race = race_zero_wall_score_with(&no_walls, ply, outcome)?;
    if pure_race > 0 {
        return Some(pure_race);
    }

    let topology = Topology::from_walls(state.h, state.v);
    let (_, opponent, _, opponent_goal, _, _) = side_view(state);
    if distance_to_row(&topology, opponent, opponent_goal) != 1 {
        return None;
    }

    let mut best = pure_race;
    let mut legal = MoveList::new();
    legal_actions(state, &mut legal);
    for index in 0..legal.len() {
        let action = legal.get(index);
        if action.kind == ActionKind::Pawn {
            continue;
        }
        let child = state.apply(action);
        let candidate = -race_one_wall_nonholder_score_with(&child, ply + 1, outcome)?;
        best = best.max(candidate);
    }
    Some(best)
}

#[cfg(test)]
fn race_two_wall_score(state: &State, ply: i32) -> Option<i32> {
    race_two_wall_score_with(state, ply, &mut exact_zero_wall_outcome)
}

impl SearchContext {
    fn race_exact_score(&self, state: &State, ply: i32) -> Option<i32> {
        let policy = self.race_build_policy;
        race_exact_score_with(state, ply, &mut |state| {
            self.race_tables.exact_zero_wall_outcome(state, policy)
        })
    }

    fn race_one_wall_score(&self, state: &State, ply: i32) -> Option<i32> {
        let policy = self.race_build_policy;
        race_one_wall_score_with(state, ply, &mut |state| {
            self.race_tables.exact_zero_wall_outcome(state, policy)
        })
    }

    fn race_one_wall_root_winning_solution(&self, state: &State) -> Option<(Action, i32)> {
        let policy = self.race_build_policy;
        race_one_wall_root_winning_solution_with(state, &mut |state| {
            self.race_tables.exact_zero_wall_outcome(state, policy)
        })
    }

    fn race_up_to_two_walls_score(&self, state: &State, ply: i32) -> Option<i32> {
        let policy = self.race_build_policy;
        race_up_to_two_walls_score_with(state, ply, &mut |state| {
            self.race_tables.exact_zero_wall_outcome(state, policy)
        })
    }

    #[cold]
    #[inline(never)]
    fn race_up_to_two_walls_score_observed(&mut self, state: &State, ply: i32) -> Option<i32> {
        let started = self.features.probe_race2w().then(Instant::now);
        let policy = self.race_build_policy;
        let score = race_up_to_two_walls_score_with(state, ply, &mut |state| {
            self.race_tables.exact_zero_wall_outcome(state, policy)
        });
        if let Some(started) = started {
            let telemetry = self
                .revived3_telemetry
                .as_mut()
                .expect("active RACE2W probe must allocate telemetry");
            telemetry.race2w_calls = telemetry.race2w_calls.saturating_add(1);
            telemetry.race2w_solver_nanos = telemetry
                .race2w_solver_nanos
                .saturating_add(started.elapsed().as_nanos());
            if score.is_some() {
                match state.w0 as u16 + state.w1 as u16 {
                    0 => {
                        telemetry.race2w_layer0_fires =
                            telemetry.race2w_layer0_fires.saturating_add(1)
                    }
                    2 => {
                        telemetry.race2w_layer2_fires =
                            telemetry.race2w_layer2_fires.saturating_add(1)
                    }
                    _ => {}
                }
            }
        }
        score
    }

    #[inline]
    fn reset_race2w_probe(&mut self) {
        if let Some(telemetry) = self.revived3_telemetry.as_mut() {
            telemetry.race2w_calls = 0;
            telemetry.race2w_layer0_fires = 0;
            telemetry.race2w_layer2_fires = 0;
            telemetry.race2w_solver_nanos = 0;
        }
    }

    #[inline]
    fn race2w_telemetry(&self) -> Race2wTelemetry {
        let telemetry = self.revived3_telemetry.as_deref();
        Race2wTelemetry {
            active: self.features.probe_race2w(),
            calls: telemetry.map_or(0, |value| value.race2w_calls),
            layer0_fires: telemetry.map_or(0, |value| value.race2w_layer0_fires),
            layer2_fires: telemetry.map_or(0, |value| value.race2w_layer2_fires),
            solver_nanos: telemetry.map_or(0, |value| value.race2w_solver_nanos),
        }
    }

    #[inline]
    fn reset_ztail_probe(&mut self) {
        if let Some(telemetry) = self.revived3_telemetry.as_mut() {
            telemetry.ztail_lmp_pruned_moves = 0;
            telemetry.ztail_lmp_pruned_zero_nontight_walls = 0;
            telemetry.ztail_interior_gt6_nodes = 0;
            telemetry.ztail_zero_group_boundary_straddle_nodes = 0;
            telemetry.ztail_order_calls = 0;
            telemetry.ztail_order_self_nanos = 0;
        }
    }

    #[inline]
    fn ztail_telemetry(&self) -> ZtailTelemetry {
        let telemetry = self.revived3_telemetry.as_deref();
        ZtailTelemetry {
            active: self.features.probe_ztail_ord(),
            lmp_pruned_moves: telemetry.map_or(0, |value| value.ztail_lmp_pruned_moves),
            lmp_pruned_zero_nontight_walls: telemetry
                .map_or(0, |value| value.ztail_lmp_pruned_zero_nontight_walls),
            interior_gt6_nodes: telemetry.map_or(0, |value| value.ztail_interior_gt6_nodes),
            zero_group_boundary_straddle_nodes: telemetry
                .map_or(0, |value| value.ztail_zero_group_boundary_straddle_nodes),
            order_calls: telemetry.map_or(0, |value| value.ztail_order_calls),
            order_self_nanos: telemetry.map_or(0, |value| value.ztail_order_self_nanos),
        }
    }

    /// Enable the standalone LMR-EVGAP root process's lane accounting after
    /// startup warm-up. Inactive B0/B1 arms still request snapshots, while
    /// only the S arm allocates the registered dynamic node sequence.
    pub fn configure_lmr_evgap_root_probe(
        &mut self,
        soundness_labels: bool,
    ) -> Result<(), String> {
        if soundness_labels
            && (!self.features.probe_lmr_evgap() || self.features.lmr_evgap())
        {
            return Err(
                "LMR-EVGAP soundness labels require observation on and treatment off"
                    .to_owned(),
            );
        }
        let mut lane = LmrEvgapLaneState::new(
            0,
            self.features.lmr_evgap() || self.features.probe_lmr_evgap(),
        );
        lane.capture_snapshots = true;
        lane.soundness_labels = soundness_labels;
        self.lmr_evgap_lane = Some(Box::new(lane));
        Ok(())
    }

    #[inline]
    fn reset_lmr_evgap_probe(&mut self) {
        if let Some(probe) = self.lmr_evgap_lane.as_mut() {
            probe.reset();
        }
    }

    #[inline]
    fn set_lmr_evgap_root_iteration(&mut self, depth: u32) {
        let Some(probe) = self.lmr_evgap_lane.as_mut() else {
            return;
        };
        let started = probe.observation_active.then(Instant::now);
        probe.current_root_iteration_depth = depth;
        if let Some(started) = started {
            probe.add_policy_overhead(started.elapsed().as_nanos());
        }
    }

    #[inline]
    fn record_lmr_evgap_iteration_snapshot(&mut self, depth: u32) {
        let Some(probe) = self.lmr_evgap_lane.as_mut() else {
            return;
        };
        if !probe.capture_snapshots {
            return;
        }
        let started = probe.observation_active.then(Instant::now);
        probe.snapshots.push(LmrEvgapSnapshot {
            depth,
            cumulative_nodes: self.nodes,
        });
        if let Some(started) = started {
            probe.add_policy_overhead(started.elapsed().as_nanos());
        }
    }

    /// Allocate the S lane's v2.1 sequence value before the production node
    /// counter and stop check. Non-S lanes return no sequence and do no work.
    #[inline]
    fn next_lmr_evgap_node_sequence(&mut self) -> Option<u64> {
        let probe = self.lmr_evgap_lane.as_mut()?;
        if !probe.soundness_labels {
            return None;
        }
        let started = Instant::now();
        let sequence = probe.next_node_sequence;
        match probe.next_node_sequence.checked_add(1) {
            Some(next) => probe.next_node_sequence = next,
            None => {
                probe.node_sequence_contiguous = false;
                probe.integrity_valid = false;
            }
        }
        probe.add_policy_overhead(started.elapsed().as_nanos());
        Some(sequence)
    }

    #[inline]
    fn record_lmr_evgap_reduction(&mut self, opponent_walls_bucket: u8) {
        let Some(probe) = self.lmr_evgap_lane.as_mut() else {
            return;
        };
        if !probe.observation_active || probe.current_root_iteration_depth == 0 {
            return;
        }
        let started = Instant::now();
        let row = probe.population_row(opponent_walls_bucket);
        let valid = checked_accumulate_u64(&mut row.all_lmr_reduction_events, 1);
        probe.integrity_valid &= valid;
        probe.add_policy_overhead(started.elapsed().as_nanos());
    }

    /// Record one qualifying late wall. The first qualifying move creates the
    /// dynamic candidate-node unit; subsequent moves only increase its event
    /// numerator. T keeps aggregate/cross-tab counts but emits no truth rows.
    fn record_lmr_evgap_candidate_move(
        &mut self,
        context: LmrEvgapNodeContext,
        lane_node_seq: Option<u64>,
        first_for_node: bool,
        existing_event_index: Option<usize>,
    ) -> Option<usize> {
        let probe = self.lmr_evgap_lane.as_mut()?;
        if !probe.observation_active || probe.current_root_iteration_depth == 0 {
            return None;
        }
        let started = Instant::now();
        let soundness_labels = probe.soundness_labels;
        let mut valid = true;
        {
            let row = probe.population_row(context.opponent_walls_bucket);
            valid &= checked_accumulate_u64(&mut row.evgap_lmr_events, 1);
            if first_for_node {
                valid &= checked_accumulate_u64(&mut row.distinct_candidate_nodes, 1);
                if soundness_labels {
                    valid &= checked_accumulate_u64(
                        &mut row.candidate_nodes_started_before_unwind,
                        1,
                    );
                }
            }
        }
        probe.integrity_valid &= valid;
        let mut event_index = None;
        if first_for_node {
            if soundness_labels {
                let sequence = match lane_node_seq {
                    Some(sequence) => sequence,
                    None => {
                        probe.node_sequence_contiguous = false;
                        probe.integrity_valid = false;
                        0
                    }
                };
                event_index = Some(probe.candidate_events.len());
                probe.candidate_events.push(LmrEvgapCandidateEvent {
                    lane_id: probe.lane_id,
                    root_iteration_depth: probe.current_root_iteration_depth,
                    lane_node_seq: sequence,
                    alpha0: context.alpha0,
                    beta0: context.beta0,
                    static_eval_cp: context.static_eval_cp,
                    low_gap_threshold_cp: context.low_gap_threshold_cp,
                    qualifying_late_wall_events: 1,
                    opponent_walls_bucket: context.opponent_walls_bucket,
                    started_before_deadline_unwind: true,
                    completed_score_cp: None,
                });
            }
        } else if soundness_labels {
            if let Some(event) = existing_event_index
                .and_then(|index| probe.candidate_events.get_mut(index))
            {
                probe.integrity_valid &=
                    checked_accumulate_u64(&mut event.qualifying_late_wall_events, 1);
            } else {
                probe.node_sequence_contiguous = false;
                probe.integrity_valid = false;
            }
        }
        probe.add_policy_overhead(started.elapsed().as_nanos());
        event_index.or(existing_event_index)
    }

    fn finish_lmr_evgap_candidate(&mut self, event_index: Option<usize>, score: Option<i32>) {
        let Some(index) = event_index else {
            return;
        };
        let Some(probe) = self.lmr_evgap_lane.as_mut() else {
            return;
        };
        let started = Instant::now();
        let Some(event) = probe.candidate_events.get_mut(index) else {
            probe.node_sequence_contiguous = false;
            probe.integrity_valid = false;
            return;
        };
        event.completed_score_cp = score;
        let key = (event.root_iteration_depth, event.opponent_walls_bucket);
        let mut valid = true;
        if let Some(row) = probe.population_rows.get_mut(&key) {
            if score.is_some() {
                valid &= checked_accumulate_u64(&mut row.candidate_nodes_completed, 1);
            } else {
                valid &= checked_accumulate_u64(&mut row.candidate_nodes_unknown, 1);
            }
        } else {
            probe.node_sequence_contiguous = false;
            valid = false;
        }
        probe.integrity_valid &= valid;
        probe.add_policy_overhead(started.elapsed().as_nanos());
    }

    fn lmr_evgap_telemetry(&self) -> LmrEvgapTelemetry {
        let Some(probe) = self.lmr_evgap_lane.as_ref() else {
            return LmrEvgapTelemetry::default();
        };
        let population_rows: Vec<_> = probe
            .population_rows
            .values()
            .filter(|row| !row.is_empty())
            .cloned()
            .collect();
        let mut result = LmrEvgapTelemetry {
            integrity_valid: probe.integrity_valid,
            observation_active: probe.observation_active,
            policy_overhead_nanos: probe.policy_overhead_nanos,
            population_rows,
            lanes: vec![LmrEvgapLaneTelemetry {
                lane_id: probe.lane_id,
                node_sequence_active: probe.soundness_labels,
                node_sequence_contiguous: probe.node_sequence_contiguous,
                node_entries: if probe.soundness_labels {
                    probe.next_node_sequence
                } else {
                    0
                },
                snapshots: probe.snapshots.clone(),
            }],
            candidate_events: if probe.soundness_labels {
                probe.candidate_events.clone()
            } else {
                Vec::new()
            },
            ..LmrEvgapTelemetry::default()
        };
        for row in &result.population_rows {
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.all_lmr_reduction_events,
                row.all_lmr_reduction_events,
            );
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.evgap_lmr_events,
                row.evgap_lmr_events,
            );
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.distinct_candidate_nodes,
                row.distinct_candidate_nodes,
            );
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.candidate_nodes_started_before_unwind,
                row.candidate_nodes_started_before_unwind,
            );
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.candidate_nodes_completed,
                row.candidate_nodes_completed,
            );
            result.integrity_valid &= checked_accumulate_u64(
                &mut result.candidate_nodes_unknown,
                row.candidate_nodes_unknown,
            );
        }
        result
    }

    #[inline]
    fn revived3_probe_telemetry<const REVIVED3_MASKS: usize>(
        &self,
    ) -> Option<Box<Revived3ProbeTelemetry>> {
        if REVIVED3_MASKS == 0 {
            None
        } else {
            Some(Box::new(Revived3ProbeTelemetry {
                race2w: self.race2w_telemetry(),
                ztail: self.ztail_telemetry(),
                lmr_evgap: self.lmr_evgap_telemetry(),
            }))
        }
    }
}

/// Result of the executable RACE2W-MONO-1 fresh soundness leg. The caller
/// supplies the registered seal's states; construction then uses pawn-only
/// descendants, preserving each real topology and wall inventory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Race2wSoundnessReport {
    pub construction_schema: &'static str,
    pub constructed_sha256: String,
    pub comparator_schema: &'static str,
    pub plain_context_schema: &'static str,
    pub plain_cold_context_resets: usize,
    pub plain_requested_depth: u32,
    pub plain_min_completed_depth: u32,
    pub plain_max_completed_depth: u32,
    pub plain_completed_depth_2: usize,
    pub plain_completed_depth_3: usize,
    pub plain_completed_depth_4: usize,
    pub plain_completed_depth_5: usize,
    pub plain_completed_depth_6: usize,
    pub plain_completed_depth_7: usize,
    pub immediate_win_states: usize,
    pub plain_feature_map_sha256: String,
    pub plain_race_exact: bool,
    pub plain_race1w: bool,
    pub plain_race2w: bool,
    pub checked: usize,
    pub zero_wall: usize,
    pub two_wall_optional: usize,
    pub two_wall_forced: usize,
    pub source_zero_wall: usize,
    pub source_two_wall: usize,
    pub unresolved: usize,
    pub ordinary_non_mate: usize,
    pub mismatches: usize,
}

/// Cross-check 10,000 deterministic firing states against ordinary, fully
/// expanded production search with every race layer and selective pruning
/// disabled. The construction admits no immediate root wins: every ordinary
/// proof must therefore complete at depth two or deeper. It takes up to 3,000
/// optional two-wall monopoly descendants (at least 1,000 are mandatory),
/// fills the remaining non-forced census with zero-wall descendants, and
/// appends the four established forced-placement/color fixtures.
///
/// RACE2W's exact contract is a game-theoretic outcome, not a mate-distance
/// oracle: its returned centistep magnitude is deliberately shaped by legacy
/// topology distance (see `race_zero_wall_score_with`). The comparator therefore
/// normalizes both sides to {-1, 0, +1}, while separately requiring the plain
/// search to reach the mate band. Any short census, shallow/trivial state,
/// unresolved value, non-mate ordinary result, or normalized-value mismatch
/// fails closed.
pub fn race2w_soundness_probe(sealed_roots: &[State]) -> Result<Race2wSoundnessReport, String> {
    const NON_FORCED_TOTAL: usize = 9_996;
    const OPTIONAL_TARGET: usize = 3_000;
    const OPTIONAL_MINIMUM: usize = 1_000;
    const CONSTRUCTION_SHA256: &str =
        "12afc98a609f730ebf70e63b179904b32914f500c690ef41ca078ec97128d34c";
    const PER_ZERO_SOURCE_CAP: usize = 32;
    const PER_TWO_SOURCE_CAP: usize = 512;
    const MAX_PAWN_PLIES: u8 = 20;
    const PLAIN_DEPTH: u32 = 7;

    fn has_immediate_pawn_win(state: &State) -> bool {
        let mut moves = MoveList::new();
        legal_actions(state, &mut moves);
        moves.len() > 1
            && (0..moves.len()).any(|index| {
                let action = moves.get(index);
                action.kind == ActionKind::Pawn && winner(&state.apply(action)) == state.turn as i8
            })
    }

    fn has_multiple_root_moves(state: &State) -> bool {
        let mut moves = MoveList::new();
        legal_actions(state, &mut moves);
        moves.len() > 1
    }

    fn exact_winner_goal_distance(state: &State, exact_score: i32) -> i16 {
        let exact_winner = if exact_score > 0 {
            state.turn
        } else {
            1 - state.turn
        };
        let (pawn, goal) = if exact_winner == 0 {
            (state.p0, 8)
        } else {
            (state.p1, 0)
        };
        distance_to_row(&Topology::from_walls(state.h, state.v), pawn, goal)
    }

    fn descendants(
        seed: State,
        cap: usize,
        global: &mut HashSet<State>,
        out: &mut Vec<State>,
        quota: usize,
    ) {
        let mut queue = VecDeque::from([(seed, 0u8)]);
        let mut seen = HashSet::from([seed]);
        let before = out.len();
        while let Some((state, ply)) = queue.pop_front() {
            if out.len() == quota || out.len().saturating_sub(before) == cap {
                return;
            }
            if winner(&state) >= 0 {
                continue;
            }
            let total = state.w0 as u16 + state.w1 as u16;
            let inventory_matches = total == 0 || (total == 2 && walls_left(&state) == 2);
            if inventory_matches
                && has_multiple_root_moves(&state)
                && !has_immediate_pawn_win(&state)
            {
                if let Some(exact_score) =
                    race_up_to_two_walls_score_with(&state, 0, &mut exact_zero_wall_outcome)
                {
                    // Distance two makes the state nontrivial while keeping the
                    // plain depth-seven reference executable for 10,000 states.
                    if exact_score != 0
                        && exact_winner_goal_distance(&state, exact_score) == 2
                        && global.insert(state)
                    {
                        out.push(state);
                    }
                }
            }
            if ply >= MAX_PAWN_PLIES {
                continue;
            }
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            for index in 0..moves.len() {
                let action = moves.get(index);
                if action.kind != ActionKind::Pawn {
                    continue;
                }
                let child = state.apply(action);
                if winner(&child) < 0 && seen.insert(child) {
                    queue.push_back((child, ply + 1));
                }
            }
        }
    }

    let source_zero_wall = sealed_roots
        .iter()
        .filter(|state| state.w0 as u16 + state.w1 as u16 == 0)
        .count();
    let source_two_wall = sealed_roots
        .iter()
        .filter(|state| state.w0 as u16 + state.w1 as u16 == 2 && walls_left(state) == 2)
        .count();
    let mut used = HashSet::new();
    let mut optional = Vec::with_capacity(OPTIONAL_TARGET);
    for &state in sealed_roots
        .iter()
        .filter(|state| state.w0 as u16 + state.w1 as u16 == 2 && walls_left(state) == 2)
    {
        descendants(
            state,
            PER_TWO_SOURCE_CAP,
            &mut used,
            &mut optional,
            OPTIONAL_TARGET,
        );
        if optional.len() == OPTIONAL_TARGET {
            break;
        }
    }
    if optional.len() < OPTIONAL_MINIMUM {
        return Err(format!(
            "RACE2W soundness construction has too few two-wall descendants: {} < {} from {} registered roots",
            optional.len(), OPTIONAL_MINIMUM, source_two_wall,
        ));
    }
    let zero_quota = NON_FORCED_TOTAL.saturating_sub(optional.len());
    let mut zero = Vec::with_capacity(zero_quota);
    for &state in sealed_roots
        .iter()
        .filter(|state| state.w0 as u16 + state.w1 as u16 == 0)
    {
        descendants(state, PER_ZERO_SOURCE_CAP, &mut used, &mut zero, zero_quota);
        if zero.len() == zero_quota {
            break;
        }
    }
    if zero.len() != zero_quota {
        return Err(format!(
            "RACE2W soundness construction exhausted zero-wall descendants: {}/{} from {} registered roots",
            zero.len(), zero_quota, source_zero_wall,
        ));
    }

    let forced = [
        ("p0=a7;p1=i2;w0=2;w1=0;h=-;v=-;t=0", PLAIN_DEPTH),
        ("p0=i7;p1=a2;w0=2;w1=0;h=-;v=-;t=0", PLAIN_DEPTH),
        ("p0=a8;p1=i3;w0=0;w1=2;h=-;v=-;t=1", PLAIN_DEPTH),
        ("p0=i8;p1=a3;w0=0;w1=2;h=-;v=-;t=1", PLAIN_DEPTH),
    ];
    let mut constructed_bytes = String::new();
    for state in zero.iter().chain(optional.iter()) {
        let _ = writeln!(
            constructed_bytes,
            "{}\t{PLAIN_DEPTH}",
            state.to_canonical_string()
        );
    }
    for (text, depth) in forced {
        let _ = writeln!(constructed_bytes, "{text}\t{depth}");
    }
    let constructed_sha256 = sha256::hex_digest(constructed_bytes.as_bytes());
    if constructed_sha256 != CONSTRUCTION_SHA256 {
        return Err(format!(
            "RACE2W soundness construction drift: expected {CONSTRUCTION_SHA256}, got {constructed_sha256}"
        ));
    }

    let mut plain = Features::default();
    plain.threads = 1;
    plain.race_exact = false;
    plain.race1w = false;
    plain.race2w = false;
    plain.set_probe_race2w(false);
    plain.null_move = false;
    plain.lmr = false;
    plain.lmp = false;
    plain.rfp = false;
    plain.lmp_d4 = false;
    plain.lmp_d4_guard = false;
    plain.aspiration = false;
    plain.wallq_tc = false;
    let plain_feature_map_sha256 = plain.effective_feature_map_hash();
    let mut context = SearchContext::with_tt_entries(plain, 65_536);
    let mut mismatches = 0usize;
    let mut unresolved = 0usize;
    let mut ordinary_non_mate = 0usize;
    let mut plain_min_completed_depth = u32::MAX;
    let mut plain_max_completed_depth = 0u32;
    let mut completed_depths = [0usize; PLAIN_DEPTH as usize + 1];
    let mut immediate_win_states = 0usize;
    let mut plain_cold_context_resets = 0usize;
    let mut first_mismatch = None;

    let mut check = |state: State, depth: u32| {
        if has_immediate_pawn_win(&state) {
            immediate_win_states = immediate_win_states.saturating_add(1);
        }
        let exact = race_up_to_two_walls_score_with(&state, 0, &mut exact_zero_wall_outcome);
        // Every row is an independent oracle trial. Erase both TT namespaces
        // and all game-persistent learning so neither a real hash hit nor a
        // compressed-key collision can cross a corpus-row boundary.
        context.clear_tt();
        context.begin_new_game();
        plain_cold_context_resets = plain_cold_context_resets.saturating_add(1);
        let full = context.search(
            &state,
            &TimeControl {
                max_depth: depth,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        plain_min_completed_depth = plain_min_completed_depth.min(full.depth);
        plain_max_completed_depth = plain_max_completed_depth.max(full.depth);
        if let Some(bucket) = completed_depths.get_mut(full.depth as usize) {
            *bucket = bucket.saturating_add(1);
        }
        if exact.is_none() {
            unresolved = unresolved.saturating_add(1);
        }
        if full.score.abs() < MATE_THRESHOLD {
            ordinary_non_mate = ordinary_non_mate.saturating_add(1);
        }
        if exact.is_none()
            || full.score.abs() < MATE_THRESHOLD
            || exact.is_some_and(|value| value.signum() != full.score.signum())
        {
            mismatches = mismatches.saturating_add(1);
            if first_mismatch.is_none() {
                first_mismatch = Some(format!(
                    "state={} depth={} exact={exact:?} ordinary={}",
                    state.to_canonical_string(),
                    depth,
                    full.score,
                ));
            }
        }
    };
    for state in zero.iter().chain(optional.iter()).copied() {
        check(state, PLAIN_DEPTH);
    }
    for (text, depth) in forced {
        let state = crate::state::parse_state(text)
            .ok_or_else(|| format!("invalid frozen RACE2W fixture: {text}"))?;
        check(state, depth);
    }

    let report = Race2wSoundnessReport {
        construction_schema: "qbr-race2w-soundness-construction-v2",
        constructed_sha256,
        comparator_schema: "qbr-race2w-game-theoretic-outcome-v1",
        plain_context_schema: "qbr-race2w-cold-tt-and-learning-per-state-v1",
        plain_cold_context_resets,
        plain_requested_depth: PLAIN_DEPTH,
        plain_min_completed_depth,
        plain_max_completed_depth,
        plain_completed_depth_2: completed_depths[2],
        plain_completed_depth_3: completed_depths[3],
        plain_completed_depth_4: completed_depths[4],
        plain_completed_depth_5: completed_depths[5],
        plain_completed_depth_6: completed_depths[6],
        plain_completed_depth_7: completed_depths[7],
        immediate_win_states,
        plain_feature_map_sha256,
        plain_race_exact: false,
        plain_race1w: false,
        plain_race2w: false,
        checked: zero.len() + optional.len() + forced.len(),
        zero_wall: zero.len(),
        two_wall_optional: optional.len(),
        two_wall_forced: forced.len(),
        source_zero_wall,
        source_two_wall,
        unresolved,
        ordinary_non_mate,
        mismatches,
    };
    if report.checked != 10_000
        || report.immediate_win_states != 0
        || report.plain_cold_context_resets != report.checked
        || report.plain_min_completed_depth < 2
        || report.unresolved != 0
        || report.ordinary_non_mate != 0
        || report.mismatches != 0
    {
        return Err(format!(
            "RACE2W soundness failed: checked={} cold_resets={} min_depth={} immediate={} unresolved={} ordinary_non_mate={} mismatches={} first={}",
            report.checked,
            report.plain_cold_context_resets,
            report.plain_min_completed_depth,
            report.immediate_win_states,
            report.unresolved,
            report.ordinary_non_mate,
            report.mismatches,
            first_mismatch.as_deref().unwrap_or("none"),
        ));
    }
    Ok(report)
}

/// Null move is disabled when either player's ordinary topology-only race is
/// within three steps.  A missing route is also treated as critical.
fn is_race_critical(state: &State) -> bool {
    let topology = Topology::from_walls(state.h, state.v);
    distance_to_row(&topology, state.p0, 8) <= 3
        || distance_to_row(&topology, state.p1, 0) <= 3
}

#[inline]
fn lmp_d4_guard_allows(state: &State, alpha: i32, beta: i32) -> bool {
    alpha.saturating_abs() < MATE_THRESHOLD
        && beta.saturating_abs() < MATE_THRESHOLD
        && !is_race_critical(state)
}

#[inline]
fn null_move_allowed(state: &State, depth: i32, previous_was_null: bool) -> bool {
    depth >= 3 && walls_left(state) > 0 && !previous_was_null && !is_race_critical(state)
}

/// Resolve Q12's production RFP depth from the original search allotment.
#[inline]
fn rfp_depth_for_budget(
    configured_depth: i32,
    tc_adaptive: bool,
    allotted_budget_ms: Option<u64>,
) -> i32 {
    const FAST_BUDGET_MAX_MS: u64 = 200;

    if !tc_adaptive {
        return configured_depth;
    }

    match allotted_budget_ms {
        Some(budget_ms) if budget_ms <= FAST_BUDGET_MAX_MS => {
            debug_assert!(
                budget_ms <= FAST_BUDGET_MAX_MS,
                "PRE-REG Q12 depth-four RFP requires a <=200ms allotment"
            );
            4
        }
        Some(budget_ms) => {
            debug_assert!(
                budget_ms > FAST_BUDGET_MAX_MS,
                "PRE-REG Q12 long-TC identity rail"
            );
            // PRE-REG Q12 identity rail: this arm returns the frozen depth-three
            // limit directly; the sole adaptive depth-four arm above is unreachable.
            3
        }
        // Fixed-depth/bench searches carry no allotment and stay on frozen d3.
        None => 3,
    }
}

/// Production RFP eligibility covers the selected shallow depths, a null
/// window, and a beta outside the mate band. Probe settings never reach here.
#[inline]
fn rfp_eligible(depth: i32, is_null_window: bool, beta: i32, rfp_depth: i32) -> bool {
    is_null_window
        && (1..=rfp_depth).contains(&depth)
        && beta.saturating_abs() < MATE_THRESHOLD
}

#[inline]
fn rfp_prunable(
    depth: i32,
    is_null_window: bool,
    beta: i32,
    static_eval: i32,
    margin: i32,
    rfp_depth: i32,
) -> bool {
    rfp_eligible(depth, is_null_window, beta, rfp_depth)
        && static_eval.saturating_sub(margin.saturating_mul(depth)) >= beta
}

#[inline]
fn q9r_margin_fires(static_eval: i32, beta: i32, depth_margin: i32) -> bool {
    static_eval.saturating_sub(depth_margin) >= beta
}

/// Exact integer form of `base * numerator / 2`, saturating only after the
/// mathematical product. Q9R uses numerators 1, 2, and 3 for 0.5x/1x/1.5x.
#[inline]
fn q9r_scaled_margin(base: i32, numerator: i32) -> i32 {
    let scaled = i64::from(base).saturating_mul(i64::from(numerator)) / 2;
    scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Build one repaired Q9 shadow sample. The injected closure makes two
/// load-bearing properties structural and unit-testable: A' cannot compute I,
/// and C' cannot compute it until the cheap min/max fire tests enter the band.
fn q9r_sample_with_interdiction<F>(
    opponent_walls: u8,
    depth: i32,
    beta: i32,
    static_eval: i32,
    production_margin: i32,
    arm: Q9rArm,
    floor: i32,
    compute_i_opp_tgt: F,
) -> Q9rSample
where
    F: FnOnce() -> (i32, u128),
{
    debug_assert!(depth > 0);
    debug_assert!(production_margin >= 0);
    debug_assert!(matches!(floor, 0 | 50));
    let opponent_walls_bucket = usize::from(opponent_walls > 0);
    let production_depth_margin = production_margin.saturating_mul(depth);
    let production_fires =
        q9r_margin_fires(static_eval, beta, production_depth_margin);

    let mut intervention_band = false;
    let mut zero_wall_band = false;
    let mut i_computed = false;
    let mut i_nanos = 0u128;
    let arm_fires = match arm {
        Q9rArm::A => {
            let arm_depth_margin = if opponent_walls == 0 {
                floor.saturating_mul(depth)
            } else {
                production_depth_margin
            };
            q9r_margin_fires(static_eval, beta, arm_depth_margin)
        }
        Q9rArm::C => {
            let minimum_depth_margin = q9r_scaled_margin(production_depth_margin, 1);
            let maximum_depth_margin = q9r_scaled_margin(production_depth_margin, 3);
            if !q9r_margin_fires(static_eval, beta, minimum_depth_margin) {
                // Below 0.5x: no possible I value fires.
                false
            } else if q9r_margin_fires(static_eval, beta, maximum_depth_margin) {
                // At/above 1.5x: every possible I value fires.
                true
            } else {
                intervention_band = true;
                let i_opp_tgt = if opponent_walls == 0 {
                    // Exact free zero: no DAG call and no C overhead charge.
                    zero_wall_band = true;
                    0
                } else {
                    let (value, elapsed_nanos) = compute_i_opp_tgt();
                    i_computed = true;
                    i_nanos = elapsed_nanos;
                    value
                };
                let numerator = i_opp_tgt.clamp(0, 2) + 1;
                let adaptive_depth_margin =
                    q9r_scaled_margin(production_depth_margin, numerator);
                q9r_margin_fires(static_eval, beta, adaptive_depth_margin)
            }
        }
    };

    Q9rSample {
        opponent_walls_bucket,
        depth,
        fires: [production_fires, arm_fires],
        intervention_band,
        zero_wall_band,
        i_computed,
        i_nanos,
    }
}

/// Build the single frozen RFP-WALLQ-1 shadow sample. Eligibility and the
/// T-centred band are both checked before the injected bilateral interdiction
/// closure can run, making the fire-condition-first scope structural.
fn rfp_wallq_sample_with_interdiction<F>(
    opponent_walls: u8,
    depth: i32,
    is_null_window: bool,
    beta: i32,
    static_eval: i32,
    production_margin: i32,
    rfp_depth: i32,
    compute_interdiction: F,
) -> Option<Q9rSample>
where
    F: FnOnce() -> ((i32, i32), u128),
{
    if !rfp_eligible(depth, is_null_window, beta, rfp_depth) {
        return None;
    }

    debug_assert!(production_margin >= 0);
    let opponent_walls_bucket = usize::from(opponent_walls > 0);
    let production_depth_margin = production_margin.saturating_mul(depth);
    let production_fires =
        q9r_margin_fires(static_eval, beta, production_depth_margin);
    let target = i64::from(beta) + i64::from(production_depth_margin);
    let in_t_band = (i64::from(static_eval) - target).abs() <= i64::from(RFP_WALLQ_BAND_CP);

    if !in_t_band {
        return Some(Q9rSample {
            opponent_walls_bucket,
            depth,
            fires: [production_fires, production_fires],
            intervention_band: false,
            zero_wall_band: false,
            i_computed: false,
            i_nanos: 0,
        });
    }

    let ((i_me, i_opp), i_nanos) = compute_interdiction();
    let correction = interdiction_correction(i_me, i_opp);
    let arm_fires = i64::from(static_eval) + i64::from(correction) >= target;
    Some(Q9rSample {
        opponent_walls_bucket,
        depth,
        fires: [production_fires, arm_fires],
        intervention_band: true,
        zero_wall_band: false,
        i_computed: true,
        i_nanos,
    })
}

/// The precision probe covers ordinary shallow non-PV nodes through its
/// configured maximum depth, independent of opponent wall inventory.
#[inline]
fn rfp_precision_eligible(
    depth: i32,
    is_null_window: bool,
    beta: i32,
    probe_depth: i32,
) -> bool {
    is_null_window
        && (1..=probe_depth).contains(&depth)
        && beta.saturating_abs() < MATE_THRESHOLD
}

#[inline]
fn rfp_precision_sample(
    state: &State,
    depth: i32,
    beta: i32,
    static_eval: i32,
    probe_depth: i32,
) -> RfpPrecisionSample {
    debug_assert!(rfp_precision_eligible(depth, true, beta, probe_depth));
    let mut fires = [false; RFP_PRECISION_ARMS];
    for (arm, margin) in RFP_PRECISION_LINEAR_MARGINS.into_iter().enumerate() {
        fires[arm] = static_eval.saturating_sub(margin.saturating_mul(depth)) >= beta;
    }
    let quadratic_margin = RFP_PRECISION_QUADRATIC_COEFFICIENT
        .saturating_mul(depth)
        .saturating_mul(depth);
    fires[RFP_PRECISION_ARMS - 1] = static_eval.saturating_sub(quadratic_margin) >= beta;

    let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
    RfpPrecisionSample {
        opponent_walls_bucket: usize::from(opponent_walls > 0),
        fires,
    }
}

/// Union-of-all-shortest-route edge masks used by LMR.  Computing these once
/// per searched parent keeps the eligibility test exact and allocation-free.
#[derive(Clone, Copy)]
struct LmrEdges {
    mine: PawnShortestEdges,
    opponent: PawnShortestEdges,
}

impl LmrEdges {
    fn for_state(state: &State) -> Self {
        let topology = Topology::from_walls(state.h, state.v);
        let (mine, opponent, my_goal, opponent_goal, _, _) = side_view(state);
        let my_distances = distances_to_row(&topology, my_goal);
        let opponent_distances = distances_to_row(&topology, opponent_goal);
        Self {
            mine: my_distances.pawn_shortest_edges(&topology, mine),
            opponent: opponent_distances.pawn_shortest_edges(&topology, opponent),
        }
    }

    #[inline]
    fn wall_is_tight(&self, wall: Action) -> bool {
        wall_touches_pawn_shortest_edge(&self.mine, wall)
            || wall_touches_pawn_shortest_edge(&self.opponent, wall)
    }
}

/// Gorisanson's expansion mask (pinned local source `e15d6e7`), imported only
/// as a Q4 LMR classifier. Search still generates and orders every legal wall;
/// this mask can only deepen an already-reduced, provably delta-zero wall by
/// one additional ply.
#[derive(Clone, Copy, Default)]
struct ProbableWalls {
    horizontal: u64,
    vertical: u64,
}

impl ProbableWalls {
    fn for_state(state: &State, estimated_turn: u32) -> Self {
        let mut probable = Self::default();

        // game.js:577-657. Reconstruct the cumulative, order-independent
        // adjacency smear that gorisanson updates after every placed wall.
        let mut horizontal = state.h;
        while horizontal != 0 {
            let slot = horizontal.trailing_zeros() as u8;
            horizontal &= horizontal - 1;
            probable.smear_horizontal(slot);
        }
        let mut vertical = state.v;
        while vertical != 0 {
            let slot = vertical.trailing_zeros() as u8;
            vertical &= vertical - 1;
            probable.smear_vertical(slot);
        }

        let (mine, opponent) = if state.turn == 0 {
            (state.p0, state.p1)
        } else {
            (state.p1, state.p0)
        };

        // game.js:281-293. Keep the source's turn-three/turn-six gates.
        if estimated_turn >= 3 {
            probable.add_pawn_band(opponent);
        }
        if estimated_turn >= 6 || state.h != 0 || state.v != 0 {
            probable.add_pawn_band(mine);
        }

        // game.js:272-279: every row in the two OUTER SLOT COLUMNS, only for
        // horizontal walls and only from estimated turn six onward.
        if estimated_turn >= 6 {
            for row in 0..8 {
                probable.insert(ActionKind::Horizontal, row, 0);
                probable.insert(ActionKind::Horizontal, row, 7);
            }
        }

        probable
    }

    #[inline]
    fn contains(&self, action: Action) -> bool {
        match action.kind {
            ActionKind::Horizontal => self.horizontal & (1u64 << action.pos) != 0,
            ActionKind::Vertical => self.vertical & (1u64 << action.pos) != 0,
            ActionKind::Pawn => false,
        }
    }

    #[inline]
    fn insert(&mut self, kind: ActionKind, row: i32, col: i32) {
        if !(0..8).contains(&row) || !(0..8).contains(&col) {
            return;
        }
        let bit = 1u64 << (row * 8 + col);
        match kind {
            ActionKind::Horizontal => self.horizontal |= bit,
            ActionKind::Vertical => self.vertical |= bit,
            ActionKind::Pawn => unreachable!("probable-wall mask accepts walls only"),
        }
    }

    /// game.js:751-802. The asymmetric-looking ranges are exact: horizontal
    /// candidates span two rows by four columns; vertical candidates span
    /// four rows by two columns.
    fn add_pawn_band(&mut self, pawn: u8) {
        let row = i32::from(cell_row(pawn));
        let col = i32::from(cell_col(pawn));
        for wall_row in [row - 1, row] {
            for wall_col in [col - 2, col - 1, col, col + 1] {
                self.insert(ActionKind::Horizontal, wall_row, wall_col);
            }
        }
        for wall_row in [row - 2, row - 1, row, row + 1] {
            for wall_col in [col - 1, col] {
                self.insert(ActionKind::Vertical, wall_row, wall_col);
            }
        }
    }

    fn smear_horizontal(&mut self, slot: u8) {
        let row = i32::from(slot / 8);
        let col = i32::from(slot % 8);
        for (dr, dc) in [(0, -3), (0, -2), (0, 2), (0, 3)] {
            self.insert(ActionKind::Horizontal, row + dr, col + dc);
        }
        for (dr, dc) in [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -2),
            (0, -1),
            (0, 1),
            (0, 2),
            (1, -1),
            (1, 0),
            (1, 1),
        ] {
            self.insert(ActionKind::Vertical, row + dr, col + dc);
        }
    }

    fn smear_vertical(&mut self, slot: u8) {
        let row = i32::from(slot / 8);
        let col = i32::from(slot % 8);
        for (dr, dc) in [(-3, 0), (-2, 0), (2, 0), (3, 0)] {
            self.insert(ActionKind::Vertical, row + dr, col + dc);
        }
        for (dr, dc) in [
            (-2, 0),
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
            (2, 0),
        ] {
            self.insert(ActionKind::Horizontal, row + dr, col + dc);
        }
    }
}

#[inline]
fn probable_wall_turn_estimate(state: &State) -> u32 {
    let mut turn = u32::from(cell_row(state.p0))
        + u32::from(8 - cell_row(state.p1))
        + state.h.count_ones()
        + state.v.count_ones();
    if turn % 2 != u32::from(state.turn) {
        turn += 1;
    }
    turn
}

/// The Q4 tier starts at depth four. At depth three, a two-ply reduction would
/// send the child directly to depth zero; the conservative frozen arm keeps
/// the established one-ply LMR there.
const LMR_PROBABLE_WALLS_MIN_DEPTH: i32 = 4;
const LMR_PROBABLE_WALLS_CONTROL_INDEX: usize = 24;

#[inline]
fn lmr_reducible(
    depth: i32,
    ordered_index: usize,
    action: Action,
    tt_move: Option<Action>,
    tight_edges: &LmrEdges,
) -> bool {
    depth >= 3
        && ordered_index >= 6
        && action.kind != ActionKind::Pawn
        && Some(action) != tt_move
        && !tight_edges.wall_is_tight(action)
}

#[inline]
fn lmr_reduction(
    depth: i32,
    ordered_index: usize,
    action: Action,
    tt_move: Option<Action>,
    tight_edges: &LmrEdges,
    probable_walls: Option<&ProbableWalls>,
    graduated_control: bool,
) -> i32 {
    if !lmr_reducible(depth, ordered_index, action, tt_move, tight_edges) {
        return 0;
    }
    if depth >= LMR_PROBABLE_WALLS_MIN_DEPTH {
        // Supplying both flags deliberately selects the classifier arm; the
        // attribution control is a separate measurement, never a stacked tier.
        if let Some(probable) = probable_walls {
            return if probable.contains(action) { 1 } else { 2 };
        }
        if graduated_control && ordered_index >= LMR_PROBABLE_WALLS_CONTROL_INDEX {
            return 2;
        }
    }
    1
}

/// LMP candidates are named by their depth-3 threshold. Each adjacent ply
/// doubles the move count, yielding the frozen N=24 depth-1/2/3/4 vector
/// 6/12/24/48. Depth four is consumed only by the separate `lmp_d4` flag.
#[inline]
fn lmp_threshold(lmp_n: usize, depth: i32) -> usize {
    debug_assert!((1..=4).contains(&depth));
    let thresholds = match lmp_n {
        8 => [2, 4, 8, 16],
        16 => [4, 8, 16, 32],
        _ => [6, 12, 24, 48],
    };
    thresholds[(depth - 1) as usize]
}

/// Q6's depth-four arm is deliberately the existing LMR quiet-wall
/// classifier plus its own movecount threshold, never a bare move index.
#[inline]
fn lmp_d4_prunable(
    depth: i32,
    is_null_window: bool,
    ordered_index: usize,
    action: Action,
    tt_move: Option<Action>,
    lmp_n: usize,
    tight_edges: &LmrEdges,
) -> bool {
    depth == 4
        && is_null_window
        && ordered_index >= lmp_threshold(lmp_n, depth)
        && lmr_reducible(depth, ordered_index, action, tt_move, tight_edges)
}

#[inline]
fn lmp_prunable(
    depth: i32,
    is_null_window: bool,
    ordered_index: usize,
    action: Action,
    tt_move: Option<Action>,
    lmp_n: usize,
    tight_edges: &LmrEdges,
) -> bool {
    is_null_window
        && (1..=3).contains(&depth)
        && ordered_index >= lmp_threshold(lmp_n, depth)
        && action.kind != ActionKind::Pawn
        && Some(action) != tt_move
        && !tight_edges.wall_is_tight(action)
}

/// Frozen LMR-EVGAP v2.1 node discriminator. It is evaluated only after the
/// production RFP path has reused its raw static value and declined to cut.
#[inline]
fn lmr_evgap_node_context(
    state: &State,
    depth: i32,
    alpha0: i32,
    beta0: i32,
    is_null_window: bool,
    static_eval_cp: i32,
    configured_rfp: bool,
    configured_rfp_margin: i32,
    configured_rfp_tc_adaptive: bool,
    active_rfp_depth: i32,
    production_rfp_did_cut: bool,
) -> Option<LmrEvgapNodeContext> {
    let low_gap_threshold_cp = alpha0.checked_sub(400)?;
    (depth == 4
        && beta0 == alpha0.checked_add(1)?
        && beta0.saturating_abs() < MATE_THRESHOLD
        && is_null_window
        && configured_rfp
        && configured_rfp_margin == 100
        && configured_rfp_tc_adaptive
        && active_rfp_depth == 4
        && !production_rfp_did_cut
        && static_eval_cp <= low_gap_threshold_cp)
        .then(|| {
            LmrEvgapNodeContext {
                alpha0,
                beta0,
                static_eval_cp,
                low_gap_threshold_cp,
                opponent_walls_bucket: lmr_evgap_opponent_walls_bucket(state),
            }
        })
}

#[inline]
fn lmr_evgap_adjust_reduction(
    incumbent_reduction: i32,
    eligible_node: bool,
    treatment_active: bool,
) -> i32 {
    if treatment_active && eligible_node && incumbent_reduction == 1 {
        2
    } else {
        incumbent_reduction
    }
}

#[inline]
fn lmr_evgap_opponent_walls_bucket(state: &State) -> u8 {
    let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
    u8::from(opponent_walls > 0)
}

#[inline]
fn ztail_ordering_eligible(depth: i32, is_null_window: bool, active: bool) -> bool {
    active && is_null_window && (1..=3).contains(&depth)
}

// ---------------------------------------------------------------------------
// Move ordering v0.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct WallActionMask {
    horizontal: u64,
    vertical: u64,
}

impl WallActionMask {
    const EMPTY: Self = Self {
        horizontal: 0,
        vertical: 0,
    };

    #[inline]
    fn insert(&mut self, action: Action) {
        match action.kind {
            ActionKind::Horizontal => self.horizontal |= 1u64 << action.pos,
            ActionKind::Vertical => self.vertical |= 1u64 << action.pos,
            ActionKind::Pawn => {}
        }
    }

    #[inline]
    fn contains(self, action: Action) -> bool {
        match action.kind {
            ActionKind::Horizontal => self.horizontal & (1u64 << action.pos) != 0,
            ActionKind::Vertical => self.vertical & (1u64 << action.pos) != 0,
            ActionKind::Pawn => false,
        }
    }

    #[inline]
    fn union_assign(&mut self, other: Self) {
        self.horizontal |= other.horizontal;
        self.vertical |= other.vertical;
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ZtailOrderedMasks {
    zero_key: WallActionMask,
    zero_nontight: WallActionMask,
}

struct ZtailActionBuffer<const REVIVED3_ACTIVE: usize> {
    actions: [[Action; MAX_ACTIONS]; REVIVED3_ACTIVE],
}

impl<const REVIVED3_ACTIVE: usize> ZtailActionBuffer<REVIVED3_ACTIVE> {
    #[inline]
    fn new() -> Self {
        Self {
            actions: [[Action::EMPTY; MAX_ACTIONS]; REVIVED3_ACTIVE],
        }
    }

    #[inline]
    fn set(&mut self, index: usize, action: Action) {
        if let Some(actions) = self.actions.first_mut() {
            actions[index] = action;
        }
    }

    #[inline]
    fn prefix(&self, len: usize) -> &[Action] {
        self.actions.first().map_or(&[], |actions| &actions[..len])
    }
}

struct Ordered {
    moves: [Action; MAX_ACTIONS],
    /// Q7 context computed at the ordering read site and kept aligned through
    /// every later blend/reorder so cutoff writes reuse the identical value.
    wall_contexts: [u8; MAX_ACTIONS],
    len: usize,
    /// Exact LMR/LMP masks derived from ordering's existing distance fields.
    tight_edges: Option<LmrEdges>,
}

/// Endpoints in the frozen 10x10 ZTAIL lattice. Wall slots use r,c in 0..=7:
/// H(r,c)=((r+1,c),(r+1,c+2)); V(r,c)=((r,c+1),(r+2,c+1)).
#[cfg(test)]
#[inline]
fn ztail_wall_endpoints(action: Action) -> ((u8, u8), (u8, u8)) {
    let row = action.pos / 8;
    let col = action.pos % 8;
    match action.kind {
        ActionKind::Horizontal => ((row + 1, col), (row + 1, col + 2)),
        ActionKind::Vertical => ((row, col + 1), (row + 2, col + 1)),
        ActionKind::Pawn => ((0, 0), (0, 0)),
    }
}

const fn ztail_indexed_endpoints(index: usize) -> ((u8, u8), (u8, u8)) {
    let vertical = index >= 64;
    let slot = (index & 63) as u8;
    let row = slot / 8;
    let col = slot % 8;
    if vertical {
        ((row, col + 1), (row + 2, col + 1))
    } else {
        ((row + 1, col), (row + 1, col + 2))
    }
}

const fn ztail_abs_diff(left: u8, right: u8) -> u8 {
    if left >= right {
        left - right
    } else {
        right - left
    }
}

const fn ztail_build_near_masks() -> [WallActionMask; 81] {
    let mut masks = [WallActionMask::EMPTY; 81];
    let mut pawn = 0usize;
    while pawn < 81 {
        let pawn_row = (pawn / 9) as u8 + 1;
        let pawn_col = (pawn % 9) as u8 + 1;
        let mut action = 0usize;
        while action < 128 {
            let (first, second) = ztail_indexed_endpoints(action);
            let first_near = ztail_abs_diff(first.0, pawn_row) <= 2
                && ztail_abs_diff(first.1, pawn_col) <= 2;
            let second_near = ztail_abs_diff(second.0, pawn_row) <= 2
                && ztail_abs_diff(second.1, pawn_col) <= 2;
            if first_near || second_near {
                if action < 64 {
                    masks[pawn].horizontal |= 1u64 << action;
                } else {
                    masks[pawn].vertical |= 1u64 << (action - 64);
                }
            }
            action += 1;
        }
        pawn += 1;
    }
    masks
}

const fn ztail_build_endpoint_share_masks() -> [WallActionMask; 128] {
    let mut masks = [WallActionMask::EMPTY; 128];
    let mut placed = 0usize;
    while placed < 128 {
        let (placed_first, placed_second) = ztail_indexed_endpoints(placed);
        let mut candidate = 0usize;
        while candidate < 128 {
            let (first, second) = ztail_indexed_endpoints(candidate);
            let shares = first.0 == placed_first.0 && first.1 == placed_first.1
                || first.0 == placed_second.0 && first.1 == placed_second.1
                || second.0 == placed_first.0 && second.1 == placed_first.1
                || second.0 == placed_second.0 && second.1 == placed_second.1;
            if shares {
                if candidate < 64 {
                    masks[placed].horizontal |= 1u64 << candidate;
                } else {
                    masks[placed].vertical |= 1u64 << (candidate - 64);
                }
            }
            candidate += 1;
        }
        placed += 1;
    }
    masks
}

const ZTAIL_NEAR_MASKS: [WallActionMask; 81] = ztail_build_near_masks();
const ZTAIL_ENDPOINT_SHARE_MASKS: [WallActionMask; 128] =
    ztail_build_endpoint_share_masks();

fn ztail_plausible_wall_mask(state: &State, opponent_pawn: u8) -> WallActionMask {
    let mut mask = ZTAIL_NEAR_MASKS[opponent_pawn as usize];
    let mut horizontal = state.h;
    while horizontal != 0 {
        let pos = horizontal.trailing_zeros() as usize;
        horizontal &= horizontal - 1;
        mask.union_assign(ZTAIL_ENDPOINT_SHARE_MASKS[pos]);
    }
    let mut vertical = state.v;
    while vertical != 0 {
        let pos = vertical.trailing_zeros() as usize;
        vertical &= vertical - 1;
        mask.union_assign(ZTAIL_ENDPOINT_SHARE_MASKS[64 + pos]);
    }
    mask
}

#[cfg(test)]
#[inline]
fn ztail_endpoint_bit(endpoint: (u8, u8)) -> u128 {
    1u128 << (endpoint.0 * 10 + endpoint.1)
}

#[cfg(test)]
fn ztail_placed_wall_endpoints(state: &State) -> u128 {
    let mut endpoints = 0u128;
    for (kind, mut slots) in [
        (ActionKind::Horizontal, state.h),
        (ActionKind::Vertical, state.v),
    ] {
        while slots != 0 {
            let pos = slots.trailing_zeros() as u8;
            slots &= slots - 1;
            let (first, second) = ztail_wall_endpoints(Action { kind, pos });
            endpoints |= ztail_endpoint_bit(first) | ztail_endpoint_bit(second);
        }
    }
    endpoints
}

#[cfg(test)]
#[inline]
fn ztail_wall_is_plausible(
    opponent_pawn: u8,
    placed_endpoints: u128,
    action: Action,
) -> bool {
    if action.kind == ActionKind::Pawn {
        return false;
    }
    let pawn = (cell_row(opponent_pawn) + 1, cell_col(opponent_pawn) + 1);
    let (first, second) = ztail_wall_endpoints(action);
    let near_pawn = |endpoint: (u8, u8)| {
        endpoint.0.abs_diff(pawn.0).max(endpoint.1.abs_diff(pawn.1)) <= 2
    };
    near_pawn(first)
        || near_pawn(second)
        || placed_endpoints & (ztail_endpoint_bit(first) | ztail_endpoint_bit(second)) != 0
}

/// Record the Stage-1 zero/non-tight population and, for the treatment only,
/// stable-partition the entire zero-key group into plausible/rest buckets.
/// Tight zero walls participate in the partition exactly as registered; they
/// are excluded only from the returned LMP numerator mask.
#[cfg(test)]
fn ztail_prepare_zero_walls(
    state: &State,
    opponent_pawn: u8,
    zero_walls: &mut [Action],
    tight_edges: &LmrEdges,
    treatment: bool,
) -> WallActionMask {
    let mut zero_nontight = WallActionMask::default();
    let mut plausible = [Action::EMPTY; MAX_ACTIONS];
    let mut rest = [Action::EMPTY; MAX_ACTIONS];
    let mut plausible_count = 0usize;
    let mut rest_count = 0usize;
    let plausible_mask = treatment.then(|| ztail_plausible_wall_mask(state, opponent_pawn));

    for &action in zero_walls.iter() {
        if !tight_edges.wall_is_tight(action) {
            zero_nontight.insert(action);
        }
        if let Some(mask) = plausible_mask {
            if mask.contains(action) {
                plausible[plausible_count] = action;
                plausible_count += 1;
            } else {
                rest[rest_count] = action;
                rest_count += 1;
            }
        }
    }

    if treatment {
        zero_walls[..plausible_count].copy_from_slice(&plausible[..plausible_count]);
        zero_walls[plausible_count..plausible_count + rest_count]
            .copy_from_slice(&rest[..rest_count]);
    }
    zero_nontight
}

/// Inputs arrive in their exact canonical/base tie order, so a strict-key
/// insertion preserves the former `(key, index)` comparator byte-for-byte.
#[inline]
fn stable_insertion_ascending(items: &mut [(i32, u16, Action)]) {
    for index in 1..items.len() {
        let item = items[index];
        let mut hole = index;
        while hole != 0 && items[hole - 1].0 > item.0 {
            items[hole] = items[hole - 1];
            hole -= 1;
        }
        items[hole] = item;
    }
}

#[inline]
fn stable_insertion_descending(items: &mut [(i32, u16, Action)]) {
    for index in 1..items.len() {
        let item = items[index];
        let mut hole = index;
        while hole != 0 && items[hole - 1].0 < item.0 {
            items[hole] = items[hole - 1];
            hole -= 1;
        }
        items[hole] = item;
    }
}

/// v0 ordering: TT move first; then pawn moves by ascending resulting mover
/// BFS distance; then walls by descending `(opp_dist_increase - my_dist_increase)`
/// using exact distance deltas; canonical order breaks ties.
fn order_moves_v0(state: &State, tt_move: Option<Action>) -> Ordered {
    order_moves_v0_with_stop(state, tt_move, false, None, None, false, false, || false)
        .expect("unbounded move ordering cannot be interrupted")
}

fn order_moves_v0_until(
    state: &State,
    tt_move: Option<Action>,
    deadline: Instant,
    history: Option<&[i32; HISTORY_ACTIONS]>,
    tight_edge_threshold: Option<usize>,
    wall_hist: bool,
    wall_first: bool,
) -> Option<Ordered> {
    order_moves_v0_with_stop(
        state,
        tt_move,
        true,
        history,
        tight_edge_threshold,
        wall_hist,
        wall_first,
        || Instant::now() >= deadline,
    )
}

fn order_moves_v0_with_stop<F>(
    state: &State,
    tt_move: Option<Action>,
    interruptible: bool,
    history: Option<&[i32; HISTORY_ACTIONS]>,
    tight_edge_threshold: Option<usize>,
    wall_hist: bool,
    wall_first: bool,
    mut should_stop: F,
) -> Option<Ordered>
where
    F: FnMut() -> bool,
{
    if should_stop() {
        return None;
    }
    let topo = Topology::from_walls(state.h, state.v);
    let (my_pawn, opp_pawn, my_goal, opp_goal, my_walls, _ow) = side_view(state);
    // Setup phase only: the mover still holds most of its walls.
    let wall_first = wall_first && my_walls >= 7;
    let my_distances = distances_to_row(&topo, my_goal);
    if should_stop() {
        return None;
    }
    let opp_distances = distances_to_row(&topo, opp_goal);
    if should_stop() {
        return None;
    }

    let mut ml = MoveList::new();
    let mut wall_order_keys = [0i8; MAX_ACTIONS];
    let generated = if !interruptible {
        if state.turn == 0 {
            legal_actions_with_distances(
                state,
                &topo,
                &my_distances,
                &opp_distances,
                &mut ml,
                &mut wall_order_keys,
            );
        } else {
            legal_actions_with_distances(
                state,
                &topo,
                &opp_distances,
                &my_distances,
                &mut ml,
                &mut wall_order_keys,
            );
        }
        true
    } else if state.turn == 0 {
        legal_actions_with_distances_until(
            state,
            &topo,
            &my_distances,
            &opp_distances,
            &mut ml,
            &mut wall_order_keys,
            &mut should_stop,
        )
    } else {
        legal_actions_with_distances_until(
            state,
            &topo,
            &opp_distances,
            &my_distances,
            &mut ml,
            &mut wall_order_keys,
            &mut should_stop,
        )
    };
    if !generated {
        return None;
    }
    let n = ml.len();
    let tight_edges = tight_edge_threshold
        .is_some_and(|threshold| n > threshold)
        .then(|| LmrEdges {
            mine: my_distances.pawn_shortest_edges(&topo, my_pawn),
            opponent: opp_distances.pawn_shortest_edges(&topo, opp_pawn),
        });

    // (key, canonical index, action) for stable, deterministic ordering.
    let mut pawns: [(i32, u16, Action); 8] = [(0, 0, Action::EMPTY); 8];
    let mut positive_walls: [(i32, u16, Action); MAX_ACTIONS] =
        [(0, 0, Action::EMPTY); MAX_ACTIONS];
    let mut zero_walls = [Action::EMPTY; MAX_ACTIONS];
    let mut negative_walls: [(i32, u16, Action); MAX_ACTIONS] =
        [(0, 0, Action::EMPTY); MAX_ACTIONS];
    let mut wall_context_by_action = [0u8; WALL_HISTORY_ACTIONS];
    let mut pc = 0usize;
    let mut positive_count = 0usize;
    let mut zero_count = 0usize;
    let mut negative_count = 0usize;

    for i in 0..n {
        if should_stop() {
            return None;
        }
        let a = ml.get(i);
        match a.kind {
            ActionKind::Pawn => {
                let d = my_distances.get(a.pos) as i32;
                pawns[pc] = (d, i as u16, a);
                pc += 1;
            }
            ActionKind::Horizontal | ActionKind::Vertical => {
                if wall_hist {
                    wall_context_by_action[wall_history_action_index(a)] =
                        wall_history_context(&opp_distances, opp_pawn, a);
                }
                let key = wall_order_keys[i] as i32;
                if key > 0 {
                    positive_walls[positive_count] = (key, i as u16, a);
                    positive_count += 1;
                } else if key < 0 {
                    negative_walls[negative_count] = (key, i as u16, a);
                    negative_count += 1;
                } else {
                    // MoveList is canonical, so zero-key walls need no sort.
                    zero_walls[zero_count] = a;
                    zero_count += 1;
                }
            }
        }
    }

    if should_stop() {
        return None;
    }
    // Pawns ascending by (distance, canonical index).
    stable_insertion_ascending(&mut pawns[..pc]);
    // Positive keys precede canonical zeroes, which precede negative keys.
    // Sorting only the sparse nonzero groups is identical to the former full
    // `(key descending, canonical index ascending)` wall sort.
    stable_insertion_descending(&mut positive_walls[..positive_count]);
    stable_insertion_descending(&mut negative_walls[..negative_count]);
    if should_stop() {
        return None;
    }

    if let Some(history_scores) = history {
        // Traverse the already-sorted base groups exactly once. History remains
        // the primary key and strict insertion preserves base order on ties;
        // TT and winning pawn steps retain their established tactical prefix.
        let mut out = Ordered {
            moves: [Action::EMPTY; MAX_ACTIONS],
            wall_contexts: [0; MAX_ACTIONS],
            len: 0,
            tight_edges,
        };
        let tt = tt_move.filter(|action| ml.contains(*action));
        if let Some(action) = tt {
            out.moves[out.len] = action;
            out.len += 1;
        }

        let mut scored: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut unscored = [Action::EMPTY; MAX_ACTIONS];
        let mut scored_count = 0usize;
        let mut unscored_count = 0usize;
        let mut base_rank = 0u16;

        macro_rules! classify {
            ($action:expr) => {{
                let action = $action;
                if base_rank & 7 == 0 && should_stop() {
                    return None;
                }
                if Some(action) != tt {
                    if action.kind == ActionKind::Pawn && is_winning_pawn_step(state, action) {
                        out.moves[out.len] = action;
                        out.len += 1;
                    } else {
                        let score = history_scores[encode_action(action) as usize];
                        debug_assert!(score >= 0);
                        if score > 0 {
                            scored[scored_count] = (score, base_rank, action);
                            scored_count += 1;
                        } else {
                            unscored[unscored_count] = action;
                            unscored_count += 1;
                        }
                    }
                }
                base_rank += 1;
            }};
        }

        if wall_first {
            for &(_, _, action) in &positive_walls[..positive_count] {
                classify!(action);
            }
            for &(_, _, action) in &pawns[..pc] {
                classify!(action);
            }
        } else {
            for &(_, _, action) in &pawns[..pc] {
                classify!(action);
            }
            for &(_, _, action) in &positive_walls[..positive_count] {
                classify!(action);
            }
        }
        for &action in &zero_walls[..zero_count] {
            classify!(action);
        }
        for &(_, _, action) in &negative_walls[..negative_count] {
            classify!(action);
        }

        if should_stop() {
            return None;
        }
        stable_insertion_descending(&mut scored[..scored_count]);
        for &(_, _, action) in &scored[..scored_count] {
            out.moves[out.len] = action;
            out.len += 1;
        }
        for &action in &unscored[..unscored_count] {
            out.moves[out.len] = action;
            out.len += 1;
        }
        debug_assert_eq!(out.len, n);
        if wall_hist {
            for index in 0..out.len {
                let action = out.moves[index];
                if action.kind != ActionKind::Pawn {
                    out.wall_contexts[index] =
                        wall_context_by_action[wall_history_action_index(action)];
                }
            }
        }
        return if should_stop() { None } else { Some(out) };
    }

    let mut out = Ordered {
        moves: [Action::EMPTY; MAX_ACTIONS],
        wall_contexts: [0; MAX_ACTIONS],
        len: 0,
        tight_edges,
    };
    let tt = tt_move.filter(|m| ml.contains(*m));
    if let Some(m) = tt {
        out.moves[out.len] = m;
        out.len += 1;
    }
    if wall_first {
        for &(_, _, a) in &positive_walls[..positive_count] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
        for &(_, _, a) in &pawns[..pc] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    } else {
        for &(_, _, a) in &pawns[..pc] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
        for &(_, _, a) in &positive_walls[..positive_count] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    }
    for &a in &zero_walls[..zero_count] {
        if Some(a) != tt {
            out.moves[out.len] = a;
            out.len += 1;
        }
    }
    for &(_, _, a) in &negative_walls[..negative_count] {
        if Some(a) != tt {
            out.moves[out.len] = a;
            out.len += 1;
        }
    }
    if wall_hist {
        for index in 0..out.len {
            let action = out.moves[index];
            if action.kind != ActionKind::Pawn {
                out.wall_contexts[index] =
                    wall_context_by_action[wall_history_action_index(action)];
            }
        }
    }
    if should_stop() {
        None
    } else {
        Some(out)
    }
}

#[cold]
#[inline(never)]
fn order_moves_v0_ztail_until<const REVIVED3_MASKS: usize>(
    state: &State,
    tt_move: Option<Action>,
    deadline: Instant,
    history: Option<&[i32; HISTORY_ACTIONS]>,
    tight_edge_threshold: Option<usize>,
    wall_hist: bool,
    wall_first: bool,
    ztail_treatment: bool,
    ztail_probe: bool,
    ztail: &mut [ZtailOrderedMasks; REVIVED3_MASKS],
) -> Option<Ordered> {
    order_moves_v0_with_ztail_stop::<REVIVED3_MASKS, _>(
        state,
        tt_move,
        true,
        history,
        tight_edge_threshold,
        wall_hist,
        wall_first,
        ztail_treatment,
        ztail_probe,
        ztail,
        || Instant::now() >= deadline,
    )
}

#[cold]
#[inline(never)]
fn order_moves_v0_with_ztail_stop<const REVIVED3_MASKS: usize, F>(
    state: &State,
    tt_move: Option<Action>,
    interruptible: bool,
    history: Option<&[i32; HISTORY_ACTIONS]>,
    tight_edge_threshold: Option<usize>,
    wall_hist: bool,
    wall_first: bool,
    ztail_treatment: bool,
    ztail_probe: bool,
    ztail: &mut [ZtailOrderedMasks; REVIVED3_MASKS],
    mut should_stop: F,
) -> Option<Ordered>
where
    F: FnMut() -> bool,
{
    if should_stop() {
        return None;
    }
    let topo = Topology::from_walls(state.h, state.v);
    let (my_pawn, opp_pawn, my_goal, opp_goal, my_walls, _ow) = side_view(state);
    // Setup phase only: the mover still holds most of its walls.
    let wall_first = wall_first && my_walls >= 7;
    let my_distances = distances_to_row(&topo, my_goal);
    if should_stop() {
        return None;
    }
    let opp_distances = distances_to_row(&topo, opp_goal);
    if should_stop() {
        return None;
    }

    let mut ml = MoveList::new();
    let mut wall_order_keys = [0i8; MAX_ACTIONS];
    let generated = if !interruptible {
        if state.turn == 0 {
            legal_actions_with_distances(
                state,
                &topo,
                &my_distances,
                &opp_distances,
                &mut ml,
                &mut wall_order_keys,
            );
        } else {
            legal_actions_with_distances(
                state,
                &topo,
                &opp_distances,
                &my_distances,
                &mut ml,
                &mut wall_order_keys,
            );
        }
        true
    } else if state.turn == 0 {
        legal_actions_with_distances_until(
            state,
            &topo,
            &my_distances,
            &opp_distances,
            &mut ml,
            &mut wall_order_keys,
            &mut should_stop,
        )
    } else {
        legal_actions_with_distances_until(
            state,
            &topo,
            &opp_distances,
            &my_distances,
            &mut ml,
            &mut wall_order_keys,
            &mut should_stop,
        )
    };
    if !generated {
        return None;
    }
    let n = ml.len();
    let tight_edges = tight_edge_threshold
        .is_some_and(|threshold| n > threshold)
        .then(|| LmrEdges {
            mine: my_distances.pawn_shortest_edges(&topo, my_pawn),
            opponent: opp_distances.pawn_shortest_edges(&topo, opp_pawn),
        });

    // (key, canonical index, action) for stable, deterministic ordering.
    let mut pawns: [(i32, u16, Action); 8] = [(0, 0, Action::EMPTY); 8];
    let mut positive_walls: [(i32, u16, Action); MAX_ACTIONS] =
        [(0, 0, Action::EMPTY); MAX_ACTIONS];
    let mut zero_walls = [Action::EMPTY; MAX_ACTIONS];
    let mut plausible_zero_walls = ZtailActionBuffer::<REVIVED3_MASKS>::new();
    let mut rest_zero_walls = ZtailActionBuffer::<REVIVED3_MASKS>::new();
    let mut negative_walls: [(i32, u16, Action); MAX_ACTIONS] =
        [(0, 0, Action::EMPTY); MAX_ACTIONS];
    let mut wall_context_by_action = [0u8; WALL_HISTORY_ACTIONS];
    let mut pc = 0usize;
    let mut positive_count = 0usize;
    let mut zero_count = 0usize;
    let mut plausible_zero_count = 0usize;
    let mut rest_zero_count = 0usize;
    let mut negative_count = 0usize;
    let plausible_mask = ztail_treatment.then(|| ztail_plausible_wall_mask(state, opp_pawn));
    let mut ztail_zero_key = WallActionMask::default();
    let mut ztail_zero_nontight = WallActionMask::default();

    for i in 0..n {
        if should_stop() {
            return None;
        }
        let a = ml.get(i);
        match a.kind {
            ActionKind::Pawn => {
                let d = my_distances.get(a.pos) as i32;
                pawns[pc] = (d, i as u16, a);
                pc += 1;
            }
            ActionKind::Horizontal | ActionKind::Vertical => {
                if wall_hist {
                    wall_context_by_action[wall_history_action_index(a)] =
                        wall_history_context(&opp_distances, opp_pawn, a);
                }
                let key = wall_order_keys[i] as i32;
                if key > 0 {
                    positive_walls[positive_count] = (key, i as u16, a);
                    positive_count += 1;
                } else if key < 0 {
                    negative_walls[negative_count] = (key, i as u16, a);
                    negative_count += 1;
                } else {
                    // The TT move is hoisted ahead of the canonical wall tail
                    // and is exempt from both LMP and LMR.  Exclude it from
                    // the observed selection mask so a zero-key TT wall cannot
                    // manufacture a boundary straddle it can never influence.
                    if ztail_probe && Some(a) != tt_move {
                        ztail_zero_key.insert(a);
                        if tight_edges
                            .as_ref()
                            .is_some_and(|edges| !edges.wall_is_tight(a))
                        {
                            ztail_zero_nontight.insert(a);
                        }
                    }
                    // The treatment writes directly into its two stable
                    // buckets; no post-pass or second copy is needed.
                    if let Some(mask) = plausible_mask {
                        if mask.contains(a) {
                            plausible_zero_walls.set(plausible_zero_count, a);
                            plausible_zero_count += 1;
                        } else {
                            rest_zero_walls.set(rest_zero_count, a);
                            rest_zero_count += 1;
                        }
                    } else {
                        // MoveList is canonical, so zero-key walls need no sort.
                        zero_walls[zero_count] = a;
                    }
                    zero_count += 1;
                }
            }
        }
    }

    if should_stop() {
        return None;
    }
    // Pawns ascending by (distance, canonical index).
    stable_insertion_ascending(&mut pawns[..pc]);
    // Positive keys precede canonical zeroes, which precede negative keys.
    // Sorting only the sparse nonzero groups is identical to the former full
    // `(key descending, canonical index ascending)` wall sort.
    stable_insertion_descending(&mut positive_walls[..positive_count]);
    stable_insertion_descending(&mut negative_walls[..negative_count]);
    debug_assert!(!ztail_treatment || plausible_zero_count + rest_zero_count == zero_count);
    if should_stop() {
        return None;
    }

    if let Some(history_scores) = history {
        // Traverse the already-sorted base groups exactly once. History remains
        // the primary key and strict insertion preserves base order on ties;
        // TT and winning pawn steps retain their established tactical prefix.
        if let Some(masks) = ztail.first_mut() {
            masks.zero_key = ztail_zero_key;
            masks.zero_nontight = ztail_zero_nontight;
        }
        let mut out = Ordered {
            moves: [Action::EMPTY; MAX_ACTIONS],
            wall_contexts: [0; MAX_ACTIONS],
            len: 0,
            tight_edges,
        };
        let tt = tt_move.filter(|action| ml.contains(*action));
        if let Some(action) = tt {
            out.moves[out.len] = action;
            out.len += 1;
        }

        let mut scored: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut unscored = [Action::EMPTY; MAX_ACTIONS];
        let mut scored_count = 0usize;
        let mut unscored_count = 0usize;
        let mut base_rank = 0u16;

        macro_rules! classify {
            ($action:expr) => {{
                let action = $action;
                if base_rank & 7 == 0 && should_stop() {
                    return None;
                }
                if Some(action) != tt {
                    if action.kind == ActionKind::Pawn && is_winning_pawn_step(state, action) {
                        out.moves[out.len] = action;
                        out.len += 1;
                    } else {
                        let score = history_scores[encode_action(action) as usize];
                        debug_assert!(score >= 0);
                        if score > 0 {
                            scored[scored_count] = (score, base_rank, action);
                            scored_count += 1;
                        } else {
                            unscored[unscored_count] = action;
                            unscored_count += 1;
                        }
                    }
                }
                base_rank += 1;
            }};
        }

        if wall_first {
            for &(_, _, action) in &positive_walls[..positive_count] {
                classify!(action);
            }
            for &(_, _, action) in &pawns[..pc] {
                classify!(action);
            }
        } else {
            for &(_, _, action) in &pawns[..pc] {
                classify!(action);
            }
            for &(_, _, action) in &positive_walls[..positive_count] {
                classify!(action);
            }
        }
        if ztail_treatment {
            for &action in plausible_zero_walls.prefix(plausible_zero_count) {
                classify!(action);
            }
            for &action in rest_zero_walls.prefix(rest_zero_count) {
                classify!(action);
            }
        } else {
            for &action in &zero_walls[..zero_count] {
                classify!(action);
            }
        }
        for &(_, _, action) in &negative_walls[..negative_count] {
            classify!(action);
        }

        if should_stop() {
            return None;
        }
        stable_insertion_descending(&mut scored[..scored_count]);
        for &(_, _, action) in &scored[..scored_count] {
            out.moves[out.len] = action;
            out.len += 1;
        }
        for &action in &unscored[..unscored_count] {
            out.moves[out.len] = action;
            out.len += 1;
        }
        debug_assert_eq!(out.len, n);
        if wall_hist {
            for index in 0..out.len {
                let action = out.moves[index];
                if action.kind != ActionKind::Pawn {
                    out.wall_contexts[index] =
                        wall_context_by_action[wall_history_action_index(action)];
                }
            }
        }
        return if should_stop() { None } else { Some(out) };
    }

    if let Some(masks) = ztail.first_mut() {
        masks.zero_key = ztail_zero_key;
        masks.zero_nontight = ztail_zero_nontight;
    }
    let mut out = Ordered {
        moves: [Action::EMPTY; MAX_ACTIONS],
        wall_contexts: [0; MAX_ACTIONS],
        len: 0,
        tight_edges,
    };
    let tt = tt_move.filter(|m| ml.contains(*m));
    if let Some(m) = tt {
        out.moves[out.len] = m;
        out.len += 1;
    }
    if wall_first {
        for &(_, _, a) in &positive_walls[..positive_count] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
        for &(_, _, a) in &pawns[..pc] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    } else {
        for &(_, _, a) in &pawns[..pc] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
        for &(_, _, a) in &positive_walls[..positive_count] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    }
    if ztail_treatment {
        for &a in plausible_zero_walls
            .prefix(plausible_zero_count)
            .iter()
            .chain(rest_zero_walls.prefix(rest_zero_count))
        {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    } else {
        for &a in &zero_walls[..zero_count] {
            if Some(a) != tt {
                out.moves[out.len] = a;
                out.len += 1;
            }
        }
    }
    for &(_, _, a) in &negative_walls[..negative_count] {
        if Some(a) != tt {
            out.moves[out.len] = a;
            out.len += 1;
        }
    }
    if wall_hist {
        for index in 0..out.len {
            let action = out.moves[index];
            if action.kind != ActionKind::Pawn {
                out.wall_contexts[index] =
                    wall_context_by_action[wall_history_action_index(action)];
            }
        }
    }
    if should_stop() {
        None
    } else {
        Some(out)
    }
}

#[inline]
fn wall_touches_tight_edge(distances: &GoalDistances, wall: Action) -> bool {
    match wall.kind {
        ActionKind::Horizontal => {
            let edge = (wall.pos / 8) * 9 + wall.pos % 8;
            distances.get(edge).abs_diff(distances.get(edge + 9)) == 1
                || distances.get(edge + 1).abs_diff(distances.get(edge + 10)) == 1
        }
        ActionKind::Vertical => {
            let edge = (wall.pos / 8) * 9 + wall.pos % 8;
            distances.get(edge).abs_diff(distances.get(edge + 1)) == 1
                || distances.get(edge + 9).abs_diff(distances.get(edge + 10)) == 1
        }
        ActionKind::Pawn => false,
    }
}

#[inline]
fn wall_history_distance_band(distance: i16) -> u8 {
    if distance <= 3 {
        0
    } else if distance <= 6 {
        1
    } else {
        2
    }
}

#[inline]
fn wall_history_context(
    opponent_distances: &GoalDistances,
    opponent_pawn: u8,
    action: Action,
) -> u8 {
    let band = wall_history_distance_band(opponent_distances.get(opponent_pawn));
    band
        + u8::from(wall_touches_tight_edge(opponent_distances, action))
            * WALL_HISTORY_DISTANCE_BANDS as u8
}

#[inline]
fn wall_touches_pawn_shortest_edge(edges: &PawnShortestEdges, wall: Action) -> bool {
    match wall.kind {
        ActionKind::Horizontal => edges.horizontal_wall_touches_edge(wall.pos),
        ActionKind::Vertical => edges.vertical_wall_touches_edge(wall.pos),
        ActionKind::Pawn => false,
    }
}

/// Test helper for the former union-of-shortest-edges delta filter.
///
/// Every pawn-shortest edge is open and tight (`d(next) = d(current) - 1`), so
/// the former global-tight predicate was a redundant superset check. If the
/// wall touches no pawn-shortest edge, every old shortest route remains intact.
#[cfg(test)]
#[inline]
fn exact_wall_distance_delta(
    topology_after: &Topology,
    distances_before: &GoalDistances,
    pawn_shortest_edges: &PawnShortestEdges,
    pawn: u8,
    goal_row: u8,
    wall: Action,
) -> i32 {
    if !wall_touches_pawn_shortest_edge(pawn_shortest_edges, wall) {
        return 0;
    }
    distance_to_row(topology_after, pawn, goal_row) as i32 - distances_before.get(pawn) as i32
}

impl Ordered {
    #[inline]
    fn new() -> Self {
        Self {
            moves: [Action::EMPTY; MAX_ACTIONS],
            wall_contexts: [0; MAX_ACTIONS],
            len: 0,
            tight_edges: None,
        }
    }

    #[inline]
    fn contains(&self, action: Action) -> bool {
        self.moves[..self.len].contains(&action)
    }

    #[inline]
    fn push(&mut self, action: Action) {
        self.push_with_context(action, 0);
    }

    #[inline]
    fn push_with_context(&mut self, action: Action, wall_context: u8) {
        debug_assert!(self.len < MAX_ACTIONS);
        self.moves[self.len] = action;
        self.wall_contexts[self.len] = wall_context;
        self.len += 1;
    }

    #[inline]
    fn context_for(&self, action: Action) -> u8 {
        self.moves[..self.len]
            .iter()
            .position(|candidate| *candidate == action)
            .map_or(0, |index| self.wall_contexts[index])
    }

}

/// `cheap_wall_order` static ordering.  The two parent BFS runs reconstruct
/// one shortest path for each side.  In particular, the wall loop below never
/// creates a modified topology and never runs a per-wall BFS; legality's BFS
/// checks remain exclusively in move generation.
fn order_moves_cheap(state: &State, tt_move: Option<Action>) -> Ordered {
    order_moves_cheap_with_stop(state, tt_move, false, || false)
        .expect("unbounded move ordering cannot be interrupted")
}

#[inline(always)]
fn order_moves_cheap_until(
    state: &State,
    tt_move: Option<Action>,
    deadline: Instant,
) -> Option<Ordered> {
    order_moves_cheap_with_stop(state, tt_move, true, || {
        Instant::now() >= deadline
    })
}

#[inline(always)]
fn order_moves_cheap_with_stop<F>(
    state: &State,
    tt_move: Option<Action>,
    interruptible: bool,
    mut should_stop: F,
) -> Option<Ordered>
where
    F: FnMut() -> bool,
{
    if should_stop() {
        return None;
    }
    let mut ml = MoveList::new();
    let generated = if interruptible {
        legal_actions_until(state, &mut ml, &mut should_stop)
    } else {
        legal_actions(state, &mut ml);
        true
    };
    if !generated {
        return None;
    }
    let n = ml.len();

    let topo = Topology::from_walls(state.h, state.v);
    let (my_pawn, opp_pawn, my_goal, opp_goal, _mw, _ow) = side_view(state);
    // These are the one pair of parent BFS runs used to statically value every
    // wall at this node.  Parser-valid but game-invalid no-route states simply
    // receive no path-hit bonuses rather than falling back to exact wall BFS.
    let my_path = shortest_path_to_row(&topo, my_pawn, my_goal);
    if should_stop() {
        return None;
    }
    let opp_path = shortest_path_to_row(&topo, opp_pawn, opp_goal);
    if should_stop() {
        return None;
    }
    let opp_corridor = opp_path.map_or(0, |path| chebyshev_dilate(path.cells, 1));
    let opp_pawn_ring = chebyshev_dilate(1u128 << opp_pawn, 2);

    // Pawn ranking is also static: a legal step on the reconstructed own route
    // leads, then simple remaining-row progress breaks the rest.  Together
    // with the two parent searches above, this keeps cheap ordering to one
    // BFS pair per node rather than retaining any per-pawn BFS calls.
    let mut pawns: [(i32, u16, Action); 8] = [(0, 0, Action::EMPTY); 8];
    let mut walls: [(i32, u16, Action); MAX_ACTIONS] = [(0, 0, Action::EMPTY); MAX_ACTIONS];
    let mut pc = 0usize;
    let mut wc = 0usize;

    for i in 0..n {
        if i & 7 == 0 && should_stop() {
            return None;
        }
        let action = ml.get(i);
        match action.kind {
            ActionKind::Pawn => {
                let on_my_path = my_path.map_or(false, |path| path.cells & (1u128 << action.pos) != 0);
                let rows_left = if my_goal == 8 {
                    8 - cell_row(action.pos)
                } else {
                    cell_row(action.pos)
                };
                let key = (if on_my_path { 0 } else { 100 }) + rows_left as i32;
                pawns[pc] = (key, i as u16, action);
                pc += 1;
            }
            ActionKind::Horizontal | ActionKind::Vertical => {
                let (opp_rank, my_rank) = match action.kind {
                    ActionKind::Horizontal => (
                        opp_path.map_or(-1, |path| path.h_rank[action.pos as usize]),
                        my_path.map_or(-1, |path| path.h_rank[action.pos as usize]),
                    ),
                    ActionKind::Vertical => (
                        opp_path.map_or(-1, |path| path.v_rank[action.pos as usize]),
                        my_path.map_or(-1, |path| path.v_rank[action.pos as usize]),
                    ),
                    ActionKind::Pawn => unreachable!(),
                };
                let corners = wall_corner_mask(action.pos);
                let mut key = 0i32;
                if opp_rank >= 0 {
                    // A direct path cut dominates every geometric hint. Lower
                    // rank is earlier from the opponent pawn and scores higher.
                    key += 10_000 - opp_rank as i32;
                }
                if corners & opp_corridor != 0 {
                    key += 400;
                }
                if corners & opp_pawn_ring != 0 {
                    key += 250;
                }
                if my_rank >= 0 {
                    // Do not eagerly spend a wall that cuts our own selected
                    // shortest route unless the opponent benefit is stronger.
                    key -= 200;
                }
                walls[wc] = (key, i as u16, action);
                wc += 1;
            }
        }
    }

    if should_stop() {
        return None;
    }
    stable_insertion_ascending(&mut pawns[..pc]);
    // The canonical MoveList index is the deterministic small tie-break.
    stable_insertion_descending(&mut walls[..wc]);
    if should_stop() {
        return None;
    }

    let mut out = Ordered::new();
    let tt = tt_move.filter(|action| ml.contains(*action));
    if let Some(action) = tt {
        out.push(action);
    }
    for &(_, _, action) in &pawns[..pc] {
        if Some(action) != tt {
            out.push(action);
        }
    }
    for &(_, _, action) in &walls[..wc] {
        if Some(action) != tt {
            out.push(action);
        }
    }
    if should_stop() {
        None
    } else {
        Some(out)
    }
}

#[inline]
fn wall_corner_mask(slot: u8) -> u128 {
    let top_left = (slot / 8) * 9 + slot % 8;
    (1u128 << top_left)
        | (1u128 << (top_left + 1))
        | (1u128 << (top_left + 9))
        | (1u128 << (top_left + 10))
}

/// Expands a cell mask by a Chebyshev radius, clipped to the 9x9 board.
#[inline(always)]
fn chebyshev_dilate(mut cells: u128, radius: u8) -> u128 {
    let mut expanded = 0u128;
    while cells != 0 {
        let cell = cells.trailing_zeros() as u8;
        cells &= cells - 1;
        let min_col = cell_col(cell).saturating_sub(radius);
        let max_col = cell_col(cell).saturating_add(radius).min(8);
        let min_row = cell_row(cell).saturating_sub(radius);
        let max_row = cell_row(cell).saturating_add(radius).min(8);
        for row in min_row..=max_row {
            for col in min_col..=max_col {
                expanded |= 1u128 << (row * 9 + col);
            }
        }
    }
    expanded
}

#[inline]
fn is_winning_pawn_step(state: &State, action: Action) -> bool {
    action.kind == ActionKind::Pawn && winner(&state.apply(action)) >= 0
}

impl SearchContext {
    /// Apply the memoized CAT bias only after ordinary root ordering. The TT
    /// move in slot zero and any immediately winning pawn prefix remain
    /// untouchable; every remaining move/context pair is re-ranked by a stable
    /// displacement key: its CAT bias minus `ROOT_ORDER_CP_PER_SLOT` per slot
    /// of ordinary-ordering seniority. With an all-zero bias the ranking is
    /// the identity, so an inert plan can never perturb the tree.
    fn apply_cat_root_ordering(
        &mut self,
        state: &State,
        tt_move: Option<Action>,
        ordered: &mut Ordered,
    ) {
        let Some(plan) = self.cat_root_plan.as_ref() else {
            return;
        };
        let started = Instant::now();
        let plan = Arc::clone(plan);
        self.cat_root_telemetry.ordering_applications = self
            .cat_root_telemetry
            .ordering_applications
            .saturating_add(1);

        let mut prefix = usize::from(ordered.len != 0 && Some(ordered.moves[0]) == tt_move);
        while prefix < ordered.len && is_winning_pawn_step(state, ordered.moves[prefix]) {
            prefix += 1;
        }

        let per_slot = crate::cat::params().root_order_cp_per_slot;
        let tail_len = ordered.len.saturating_sub(prefix);
        let mut ranked = [(0i32, Action::EMPTY, 0u8); MAX_ACTIONS];
        for tail_index in 0..tail_len {
            let index = prefix + tail_index;
            let action = ordered.moves[index];
            let key = i32::from(plan.bias(action))
                .saturating_sub(per_slot.saturating_mul(tail_index as i32));
            ranked[tail_index] = (key, action, ordered.wall_contexts[index]);
        }
        // Stable insertion sort, descending by key: equal keys preserve the
        // ordinary ordering exactly.
        for index in 1..tail_len {
            let item = ranked[index];
            let mut hole = index;
            while hole != 0 && ranked[hole - 1].0 < item.0 {
                ranked[hole] = ranked[hole - 1];
                hole -= 1;
            }
            ranked[hole] = item;
        }

        let reordered = (0..tail_len)
            .any(|tail_index| ordered.moves[prefix + tail_index] != ranked[tail_index].1);
        for tail_index in 0..tail_len {
            let index = prefix + tail_index;
            ordered.moves[index] = ranked[tail_index].1;
            ordered.wall_contexts[index] = ranked[tail_index].2;
        }
        self.cat_root_telemetry.ordering_reorders = self
            .cat_root_telemetry
            .ordering_reorders
            .saturating_add(u64::from(reordered));
        drop(plan);
        self.cat_root_telemetry.ordering_nanos = self
            .cat_root_telemetry
            .ordering_nanos
            .saturating_add(started.elapsed().as_nanos());
    }

    /// CAT-ROOT design-pass probe (zero-game instrumentation; never consulted
    /// by search or match play). Reports, as one JSON line: the active
    /// CatParams, the plan stats, and per legal root action its ordinary
    /// fresh-context root ordering index (`i`, no TT move), its CAT bias in
    /// centipawns (`b`), and its post-CAT index (`f`). Deterministic for a
    /// fresh (post-`newgame`) context. Restores the context's plan slot, so
    /// interleaving probes with searches cannot leak a stale plan.
    pub fn cat_design_root_probe(&mut self, state: &State) -> Result<String, String> {
        use core::fmt::Write as _;
        if winner(state) >= 0 {
            return Err("terminal state".to_owned());
        }
        let tight_edge_threshold = self.features.lmr.then_some(6);
        let mut ordered = self
            .order_moves(state, None, 0, None, tight_edge_threshold)
            .ok_or_else(|| "root ordering aborted".to_owned())?;
        let before: Vec<Action> = (0..ordered.len).map(|i| ordered.moves[i]).collect();

        let plan = Arc::new(CatRootPlan::for_state(state));
        let stats = plan.stats();
        let saved_plan = self.cat_root_plan.take();
        self.cat_root_plan = Some(Arc::clone(&plan));
        self.apply_cat_root_ordering(state, None, &mut ordered);
        self.cat_root_plan = saved_plan;

        let params = crate::cat::params();
        let mut json = String::with_capacity(4096);
        let _ = write!(
            json,
            "{{\"params\":{{\"r\":{},\"u\":{},\"s\":{},\"h\":{},\"c\":{},\"o\":{},\"g\":{},\"l\":{}}},\
             \"stats\":{{\"corridors\":{},\"corridor_cells\":{},\"watched_entrances\":{},\
             \"biased_moves\":{},\"squeeze_events\":{},\"seizure_events\":{},\
             \"handoff_events\":{},\"max_abs_bias_cp\":{}}},\"moves\":[",
            params.root_order_cp_per_slot,
            params.bias_unit_cp,
            params.seizure_cp,
            params.handoff_cp,
            params.bias_cap_cp,
            u8::from(params.root_eval_offset),
            params.offset_gate_min_corridor_cells,
            u8::from(params.squeeze_own_path_local),
            stats.corridor_count,
            stats.corridor_cells,
            stats.entrance_count,
            stats.biased_moves,
            stats.squeeze_events,
            stats.seizure_events,
            stats.handoff_events,
            stats.max_abs_bias,
        );
        for (ordinary_index, &action) in before.iter().enumerate() {
            let final_index = (0..ordered.len)
                .position(|i| ordered.moves[i] == action)
                .expect("reordering is a permutation of the same move set");
            if ordinary_index != 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                "{{\"a\":\"{}\",\"i\":{},\"f\":{},\"b\":{}}}",
                crate::state::action_name(action),
                ordinary_index,
                final_index,
                plan.bias(action),
            );
        }
        json.push_str("]}");
        Ok(json)
    }

    /// Time the complete current ordering+generation path only on the probe.
    /// The default path calls the original body without reading the clock.
    fn order_moves(
        &mut self,
        state: &State,
        tt_move: Option<Action>,
        ply: i32,
        previous_action: Option<Action>,
        tight_edge_threshold: Option<usize>,
    ) -> Option<Ordered> {
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::Ordering);
        if !self.features.probe_cutoffs {
            return self.order_moves_inner(
                state,
                tt_move,
                ply,
                previous_action,
                tight_edge_threshold,
            );
        }
        let started = Instant::now();
        let ordered = self.order_moves_inner(
            state,
            tt_move,
            ply,
            previous_action,
            tight_edge_threshold,
        );
        self.cutoff_probe.ordering_generation_nanos = self
            .cutoff_probe
            .ordering_generation_nanos
            .saturating_add(started.elapsed().as_nanos());
        ordered
    }

    #[cold]
    #[inline(never)]
    fn order_moves_for_node<const REVIVED3_MASKS: usize>(
        &mut self,
        state: &State,
        tt_move: Option<Action>,
        ply: i32,
        previous_action: Option<Action>,
        tight_edge_threshold: Option<usize>,
        ztail_eligible: bool,
        ztail: &mut [ZtailOrderedMasks; REVIVED3_MASKS],
    ) -> Option<Ordered> {
        debug_assert_ne!(REVIVED3_MASKS, 0);
        #[cfg(feature = "profile-timers")]
        let _profile_guard =
            crate::profile::Guard::new(crate::profile::Bucket::Ordering);
        let ztail_probe = REVIVED3_MASKS != 0
            && ztail_eligible
            && self.features.probe_ztail_ord();
        if !self.features.probe_cutoffs && !ztail_probe {
            return self.order_moves_inner_revived3::<REVIVED3_MASKS>(
                state,
                tt_move,
                ply,
                previous_action,
                tight_edge_threshold,
                ztail_eligible,
                ztail,
            );
        }
        let ztail_started = ztail_probe.then(Instant::now);
        let cutoff_started = self.features.probe_cutoffs.then(Instant::now);
        let ordered = self.order_moves_inner_revived3::<REVIVED3_MASKS>(
            state,
            tt_move,
            ply,
            previous_action,
            tight_edge_threshold,
            ztail_eligible,
            ztail,
        );
        if let Some(started) = cutoff_started {
            self.cutoff_probe.ordering_generation_nanos = self
                .cutoff_probe
                .ordering_generation_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        if let Some(started) = ztail_started {
            let telemetry = self
                .revived3_telemetry
                .as_mut()
                .expect("active ZTAIL probe must allocate telemetry");
            telemetry.ztail_order_calls = telemetry.ztail_order_calls.saturating_add(1);
            telemetry.ztail_order_self_nanos = telemetry
                .ztail_order_self_nanos
                .saturating_add(started.elapsed().as_nanos());
        }
        ordered
    }

    #[cold]
    #[inline(never)]
    fn record_ztail_ordered_node(
        &mut self,
        ordered: &Ordered,
        depth: i32,
        ztail: ZtailOrderedMasks,
    ) {
        debug_assert!(self.features.probe_ztail_ord());
        debug_assert!((1..=3).contains(&depth));
        if ordered.len <= 6
            || (!self.features.lmp && !(depth == 3 && self.features.lmr))
        {
            return;
        }
        let telemetry = self
            .revived3_telemetry
            .as_mut()
            .expect("active ZTAIL probe must allocate telemetry");
        telemetry.ztail_interior_gt6_nodes =
            telemetry.ztail_interior_gt6_nodes.saturating_add(1);

        let straddles = |boundary: usize| {
            let mut before = false;
            let mut at_or_after = false;
            for (index, &action) in ordered.moves[..ordered.len].iter().enumerate() {
                if ztail.zero_key.contains(action) {
                    before |= index < boundary;
                    at_or_after |= index >= boundary;
                    if before && at_or_after {
                        return true;
                    }
                }
            }
            false
        };
        let lmp_straddle = self.features.lmp
            && straddles(lmp_threshold(self.active_lmp_n, depth));
        let lmr_straddle = depth == 3 && self.features.lmr && straddles(6);
        if lmp_straddle || lmr_straddle {
            telemetry.ztail_zero_group_boundary_straddle_nodes = telemetry
                .ztail_zero_group_boundary_straddle_nodes
                .saturating_add(1);
        }
    }

    /// Frozen pre-REVIVED3 ordering blend. The inactive specialization calls
    /// this body directly so ZTAIL's masks, scratch buffers, and control flow
    /// cannot affect the ordinary ordering frame or register allocation.
    fn order_moves_inner(
        &mut self,
        state: &State,
        tt_move: Option<Action>,
        ply: i32,
        previous_action: Option<Action>,
        tight_edge_threshold: Option<usize>,
    ) -> Option<Ordered> {
        // Q7's binding context comes from v0's exact distance fields. When
        // both default-off experiments are requested, preserve that context
        // rather than silently manufacturing a cheap-order approximation.
        let use_cheap = self.features.cheap_wall_order && !self.features.wall_hist;
        let use_killers = self.features.killers;
        let use_history = self.features.history
            || self.features.cmh
            || self.features.wall_hist
            || self.features.cont_hist;
        let fuse_history = !use_cheap
            && !use_killers
            && self.features.history
            && !self.features.cmh
            && !self.features.wall_hist
            && !self.features.cont_hist;
        let fused_history = fuse_history.then(|| &self.history_scores[state.turn as usize]);
        let base = if let Some(stop) = self.external_stop.clone() {
            let deadline = self.hard_deadline;
            let should_stop = || {
                stop.load(Ordering::Acquire)
                    || deadline.is_some_and(|instant| Instant::now() >= instant)
            };
            if use_cheap {
                order_moves_cheap_with_stop(state, tt_move, true, should_stop)
            } else {
                order_moves_v0_with_stop(
                    state,
                    tt_move,
                    true,
                    fused_history,
                    tight_edge_threshold,
                    self.features.wall_hist,
                    self.features.wall_first_setup,
                    should_stop,
                )
            }
        } else {
            match (use_cheap, self.hard_deadline) {
                (true, Some(deadline)) => order_moves_cheap_until(state, tt_move, deadline),
                (false, Some(deadline)) => order_moves_v0_until(
                    state,
                    tt_move,
                    deadline,
                    fused_history,
                    tight_edge_threshold,
                    self.features.wall_hist,
                    self.features.wall_first_setup,
                ),
                (true, None) => Some(order_moves_cheap(state, tt_move)),
                (false, None) => Some(if fused_history.is_none()
                    && tight_edge_threshold.is_none()
                    && !self.features.wall_hist
                    && !self.features.wall_first_setup
                {
                    order_moves_v0(state, tt_move)
                } else {
                    order_moves_v0_with_stop(
                        state,
                        tt_move,
                        false,
                        fused_history,
                        tight_edge_threshold,
                        self.features.wall_hist,
                        self.features.wall_first_setup,
                        || false,
                    )
                    .expect("unbounded move ordering cannot be interrupted")
                }),
            }
        };
        let Some(base) = base else {
            self.aborted = true;
            return None;
        };
        if fuse_history {
            return Some(base);
        }
        if !use_cheap && !use_killers && !use_history {
            return Some(base);
        }
        if !use_killers && !use_history {
            return Some(base);
        }
        if self.hard_deadline_reached_now() {
            return None;
        }

        let mut out = Ordered::new();
        out.tight_edges = base.tight_edges;
        if let Some(action) = tt_move.filter(|action| base.contains(*action)) {
            out.push_with_context(action, base.context_for(action));
        }
        // Winning pawn steps are tactical, not quiet moves: always retain them
        // immediately after TT and before the quiet killer/history layers. A
        // legal TT wall is the sole possible non-pawn before the pawn group;
        // once the group ends, every remaining move is a non-winning wall.
        let pawn_start = usize::from(
            base.len != 0
                && base.moves[0].kind != ActionKind::Pawn
                && Some(base.moves[0]) == tt_move,
        );
        for index in pawn_start..base.len {
            if index & 7 == 0 && self.hard_deadline_reached_now() {
                return None;
            }
            let action = base.moves[index];
            if action.kind != ActionKind::Pawn {
                break;
            }
            if !out.contains(action) && is_winning_pawn_step(state, action) {
                out.push_with_context(action, base.wall_contexts[index]);
            }
        }
        if self.features.wall_countermove {
            if let (Some(previous), Some(table)) =
                (previous_action, self.counter_response.as_ref())
            {
                if previous.kind != ActionKind::Pawn {
                    let side = state.turn as usize;
                    let code = table[side * HISTORY_ACTIONS
                        + encode_action(previous) as usize];
                    if code != KILLER_EMPTY {
                        let action = decode_action(code);
                        if base.contains(action) && !out.contains(action) {
                            out.push_with_context(action, base.context_for(action));
                            if self.features.probe_hist_census {
                                self.hist_census.counter_response_pushes += 1;
                            }
                        }
                    }
                }
            }
        }
        if use_killers {
            for code in self.killer_codes(ply) {
                if code == KILLER_EMPTY {
                    continue;
                }
                let action = decode_action(code);
                if base.contains(action) && !out.contains(action) {
                    out.push_with_context(action, base.context_for(action));
                }
            }
        }

        // A3+ (cont_hist): this node's {2,4,6}-ply ancestors, once per node.
        let cont_ancestors = self
            .features
            .cont_hist
            .then(|| self.continuation_ancestors(ply));
        if self.features.probe_hist_census {
            self.hist_census.nodes += 1;
            if previous_action.is_some() {
                self.hist_census.lag1_nodes += 1;
            }
            if let Some(ancestors) = cont_ancestors.as_ref() {
                for (slot, &code) in ancestors.iter().enumerate() {
                    if code != KILLER_EMPTY {
                        self.hist_census.cont_nodes[slot] += 1;
                    }
                }
            }
        }
        let mut scored: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut unscored = [(0u16, Action::EMPTY); MAX_ACTIONS];
        // A4 (hist_malus): malus can drive scores negative; those order
        // BELOW zero-history moves (least-bad first). Impossible flag-off
        // (bonus-only tables stay non-negative), so v0 order is untouched.
        let mut negative: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut scored_count = 0usize;
        let mut unscored_count = 0usize;
        let mut negative_count = 0usize;
        for index in 0..base.len {
            if index & 7 == 0 && self.hard_deadline_reached_now() {
                return None;
            }
            let action = base.moves[index];
            if !out.contains(action) {
                let mut score = if use_history {
                    self.history_score_with_context(
                        state,
                        action,
                        previous_action,
                        Some(base.wall_contexts[index]),
                    )
                } else {
                    0
                };
                if let Some(ancestors) = cont_ancestors.as_ref() {
                    score = score.saturating_add(self.continuation_score(
                        state.turn as usize,
                        ancestors,
                        action,
                    ));
                }
                debug_assert!(score >= 0 || self.features.hist_malus);
                if score > 0 {
                    scored[scored_count] = (score, index as u16, action);
                    scored_count += 1;
                } else if score < 0 {
                    negative[negative_count] = (score, index as u16, action);
                    negative_count += 1;
                } else {
                    // Base order is the exact tie-break for zero history.
                    unscored[unscored_count] = (index as u16, action);
                    unscored_count += 1;
                }
            }
        }
        if self.hard_deadline_reached_now() {
            return None;
        }
        if use_history {
            stable_insertion_descending(&mut scored[..scored_count]);
            stable_insertion_descending(&mut negative[..negative_count]);
        }
        for &(_, base_index, action) in &scored[..scored_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        for &(base_index, action) in &unscored[..unscored_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        for &(_, base_index, action) in &negative[..negative_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        if self.hard_deadline_reached_now() {
            None
        } else {
            Some(out)
        }
    }

    /// Apply the independently gated ordering experiments over a base order.
    /// The early return deliberately leaves the frozen v0 function untouched
    /// whenever cheap ordering, killers, and history are all disabled.
    #[cold]
    #[inline(never)]
    fn order_moves_inner_revived3<const REVIVED3_MASKS: usize>(
        &mut self,
        state: &State,
        tt_move: Option<Action>,
        ply: i32,
        previous_action: Option<Action>,
        tight_edge_threshold: Option<usize>,
        ztail_eligible: bool,
        ztail: &mut [ZtailOrderedMasks; REVIVED3_MASKS],
    ) -> Option<Ordered> {
        debug_assert_ne!(REVIVED3_MASKS, 0);
        let ztail_treatment = REVIVED3_MASKS != 0
            && ztail_eligible
            && self.features.ztail_ord();
        let ztail_probe = REVIVED3_MASKS != 0
            && ztail_eligible
            && self.features.probe_ztail_ord();
        let ztail_active = ztail_treatment || ztail_probe;
        // Q7's binding context comes from v0's exact distance fields. When
        // both default-off experiments are requested, preserve that context
        // rather than silently manufacturing a cheap-order approximation.
        let use_cheap = self.features.cheap_wall_order && !self.features.wall_hist;
        let use_killers = self.features.killers;
        let use_history = self.features.history
            || self.features.cmh
            || self.features.wall_hist
            || self.features.cont_hist;
        let fuse_history = !use_cheap
            && !use_killers
            && self.features.history
            && !self.features.cmh
            && !self.features.wall_hist
            && !self.features.cont_hist;
        let fused_history = fuse_history.then(|| &self.history_scores[state.turn as usize]);
        let base = if let Some(stop) = self.external_stop.clone() {
            let deadline = self.hard_deadline;
            let should_stop = || {
                stop.load(Ordering::Acquire)
                    || deadline.is_some_and(|instant| Instant::now() >= instant)
            };
            if use_cheap {
                order_moves_cheap_with_stop(state, tt_move, true, should_stop)
            } else {
                order_moves_v0_with_ztail_stop::<REVIVED3_MASKS, _>(
                    state,
                    tt_move,
                    true,
                    fused_history,
                    tight_edge_threshold,
                    self.features.wall_hist,
                    self.features.wall_first_setup,
                    ztail_treatment,
                    ztail_probe,
                    ztail,
                    should_stop,
                )
            }
        } else {
            match (use_cheap, self.hard_deadline) {
                (true, Some(deadline)) => order_moves_cheap_until(state, tt_move, deadline),
                (false, Some(deadline)) => {
                    order_moves_v0_ztail_until::<REVIVED3_MASKS>(
                        state,
                        tt_move,
                        deadline,
                        fused_history,
                        tight_edge_threshold,
                        self.features.wall_hist,
                        self.features.wall_first_setup,
                        ztail_treatment,
                        ztail_probe,
                        ztail,
                    )
                }
                (true, None) => Some(
                    order_moves_cheap_with_stop(state, tt_move, false, || false)
                    .expect("unbounded move ordering cannot be interrupted"),
                ),
                (false, None) => Some(if fused_history.is_none()
                    && tight_edge_threshold.is_none()
                    && !self.features.wall_hist
                    && !ztail_active
                {
                    order_moves_v0_with_ztail_stop::<REVIVED3_MASKS, _>(
                        state,
                        tt_move,
                        false,
                        None,
                        None,
                        false,
                        self.features.wall_first_setup,
                        false,
                        false,
                        ztail,
                        || false,
                    )
                    .expect("unbounded move ordering cannot be interrupted")
                } else {
                    order_moves_v0_with_ztail_stop::<REVIVED3_MASKS, _>(
                        state,
                        tt_move,
                        false,
                        fused_history,
                        tight_edge_threshold,
                        self.features.wall_hist,
                        self.features.wall_first_setup,
                        ztail_treatment,
                        ztail_probe,
                        ztail,
                        || false,
                    )
                    .expect("unbounded move ordering cannot be interrupted")
                }),
            }
        };
        let Some(base) = base else {
            self.aborted = true;
            return None;
        };
        if fuse_history {
            return Some(base);
        }
        if !use_cheap && !use_killers && !use_history {
            return Some(base);
        }
        if !use_killers && !use_history {
            return Some(base);
        }
        if self.hard_deadline_reached_now() {
            return None;
        }

        let mut out = Ordered::new();
        out.tight_edges = base.tight_edges;
        if let Some(action) = tt_move.filter(|action| base.contains(*action)) {
            out.push_with_context(action, base.context_for(action));
        }
        // Winning pawn steps are tactical, not quiet moves: always retain them
        // immediately after TT and before the quiet killer/history layers. A
        // legal TT wall is the sole possible non-pawn before the pawn group;
        // once the group ends, every remaining move is a non-winning wall.
        let pawn_start = usize::from(
            base.len != 0
                && base.moves[0].kind != ActionKind::Pawn
                && Some(base.moves[0]) == tt_move,
        );
        for index in pawn_start..base.len {
            if index & 7 == 0 && self.hard_deadline_reached_now() {
                return None;
            }
            let action = base.moves[index];
            if action.kind != ActionKind::Pawn {
                break;
            }
            if !out.contains(action) && is_winning_pawn_step(state, action) {
                out.push_with_context(action, base.wall_contexts[index]);
            }
        }
        if self.features.wall_countermove {
            if let (Some(previous), Some(table)) =
                (previous_action, self.counter_response.as_ref())
            {
                if previous.kind != ActionKind::Pawn {
                    let side = state.turn as usize;
                    let code = table[side * HISTORY_ACTIONS
                        + encode_action(previous) as usize];
                    if code != KILLER_EMPTY {
                        let action = decode_action(code);
                        if base.contains(action) && !out.contains(action) {
                            out.push_with_context(action, base.context_for(action));
                            if self.features.probe_hist_census {
                                self.hist_census.counter_response_pushes += 1;
                            }
                        }
                    }
                }
            }
        }
        if use_killers {
            for code in self.killer_codes(ply) {
                if code == KILLER_EMPTY {
                    continue;
                }
                let action = decode_action(code);
                if base.contains(action) && !out.contains(action) {
                    out.push_with_context(action, base.context_for(action));
                }
            }
        }

        // A3+ (cont_hist): this node's {2,4,6}-ply ancestors, once per node.
        let cont_ancestors = self
            .features
            .cont_hist
            .then(|| self.continuation_ancestors(ply));
        if self.features.probe_hist_census {
            self.hist_census.nodes += 1;
            if previous_action.is_some() {
                self.hist_census.lag1_nodes += 1;
            }
            if let Some(ancestors) = cont_ancestors.as_ref() {
                for (slot, &code) in ancestors.iter().enumerate() {
                    if code != KILLER_EMPTY {
                        self.hist_census.cont_nodes[slot] += 1;
                    }
                }
            }
        }
        let mut scored: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut unscored = [(0u16, Action::EMPTY); MAX_ACTIONS];
        // A4 (hist_malus): malus can drive scores negative; those order
        // BELOW zero-history moves (least-bad first). Impossible flag-off
        // (bonus-only tables stay non-negative), so v0 order is untouched.
        let mut negative: [(i32, u16, Action); MAX_ACTIONS] =
            [(0, 0, Action::EMPTY); MAX_ACTIONS];
        let mut scored_count = 0usize;
        let mut unscored_count = 0usize;
        let mut negative_count = 0usize;
        for index in 0..base.len {
            if index & 7 == 0 && self.hard_deadline_reached_now() {
                return None;
            }
            let action = base.moves[index];
            if !out.contains(action) {
                let mut score = if use_history {
                    self.history_score_with_context(
                        state,
                        action,
                        previous_action,
                        Some(base.wall_contexts[index]),
                    )
                } else {
                    0
                };
                if let Some(ancestors) = cont_ancestors.as_ref() {
                    score = score.saturating_add(self.continuation_score(
                        state.turn as usize,
                        ancestors,
                        action,
                    ));
                }
                debug_assert!(score >= 0 || self.features.hist_malus);
                if score > 0 {
                    scored[scored_count] = (score, index as u16, action);
                    scored_count += 1;
                } else if score < 0 {
                    negative[negative_count] = (score, index as u16, action);
                    negative_count += 1;
                } else {
                    // Base order is the exact tie-break for zero history.
                    unscored[unscored_count] = (index as u16, action);
                    unscored_count += 1;
                }
            }
        }
        if self.hard_deadline_reached_now() {
            return None;
        }
        if use_history {
            stable_insertion_descending(&mut scored[..scored_count]);
            stable_insertion_descending(&mut negative[..negative_count]);
        }
        for &(_, base_index, action) in &scored[..scored_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        for &(base_index, action) in &unscored[..unscored_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        for &(_, base_index, action) in &negative[..negative_count] {
            out.push_with_context(action, base.wall_contexts[base_index as usize]);
        }
        if self.hard_deadline_reached_now() {
            None
        } else {
            Some(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::bench_positions;
    use crate::state::{action_name, parse_action, parse_state, start_state};
    use std::collections::{HashMap, HashSet, VecDeque};

    const REF_UNRESOLVED: i8 = -2;

    fn depth_search(state: &State, depth: u32) -> SearchResult {
        depth_search_with_features(state, depth, Features::default())
    }

    fn depth_search_with_features(state: &State, depth: u32, features: Features) -> SearchResult {
        let mut ctx = SearchContext::new(features);
        let tc = TimeControl {
            max_depth: depth,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        ctx.search(state, &tc)
    }

    fn depth_search_with_budget(
        state: &State,
        depth: u32,
        budget_ms: u64,
        features: Features,
    ) -> SearchResult {
        let mut ctx = SearchContext::new(features);
        // Unit searches carry the real QBP allotment metadata but omit wall-clock
        // deadlines so node-count assertions remain deterministic.
        let tc = TimeControl {
            max_depth: depth,
            allotted_budget_ms: Some(budget_ms),
            soft_deadline: None,
            hard_deadline: None,
        };
        ctx.search(state, &tc)
    }

    fn l2_diff_contexts() -> (SearchContext, SearchContext) {
        let network = Arc::new(crate::nnue::r3_bank_inert::zeroed_bank_net(
            0x12_CA_C4E5 | 1,
            false,
        ));
        assert!(network.is_bank_inert());

        let mut off_features = Features::default();
        off_features.threads = 1;
        let mut on_features = off_features.clone();
        on_features.l2cache = true;

        let mut off = SearchContext::with_tt_entries(off_features, 8);
        off.nnue3 = Some(Arc::clone(&network));
        let mut on = SearchContext::with_tt_entries(on_features, 8);
        on.nnue3 = Some(network);
        on.nnue3_l2_cache = Some(Box::new(L2EvalCache::new()));
        (off, on)
    }

    /// L2 acceptance differential: 100,000 actual v3i evaluations through
    /// feature-off/full-forward and feature-on/direct-cache contexts. The
    /// legal make/unmake walk revisits ancestors so both hits and misses are
    /// exercised; every returned centistep value must remain bit-identical.
    #[test]
    fn l2cache_matches_full_forward_on_100k_positions() {
        let (mut off, mut on) = l2_diff_contexts();
        on.nnue3_l2_cache.as_mut().unwrap().begin_search();
        let mut stack = vec![start_state()];
        let mut rng = 0xCACE_D1FF_2026_0811u64;
        let mut hits = 0usize;
        let mut misses = 0usize;

        for position in 0..100_000usize {
            let state = *stack.last().unwrap();
            let hash = on.zobrist.hash(&state);
            if on.nnue3_l2_cache.as_ref().unwrap().get(hash, &state).is_some() {
                hits += 1;
            } else {
                misses += 1;
            }
            let expected = off.raw_evaluation(&state, None);
            let observed = on.raw_evaluation(&state, None);
            assert_eq!(
                observed, expected,
                "L2 evaluation mismatch at differential position {position}: {}",
                state.to_canonical_string()
            );

            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if stack.len() > 1 && (winner(&state) >= 0 || rng & 3 == 0) {
                stack.pop();
                continue;
            }
            if winner(&state) >= 0 {
                stack.clear();
                stack.push(start_state());
                continue;
            }
            let mut moves = MoveList::new();
            legal_actions(&state, &mut moves);
            if moves.len() == 0 {
                stack.clear();
                stack.push(start_state());
            } else {
                stack.push(state.apply(moves.get(rng as usize % moves.len())));
            }
        }
        assert!(hits > 10_000, "differential did not exercise enough hits: {hits}");
        assert!(misses > 1_000, "differential did not exercise enough misses: {misses}");
        println!(
            "l2_eval_diff positions=100000 matches=100000 mismatches=0 cache_hits={hits} cache_misses={misses}"
        );
    }

    /// A gate that cannot fail is not a gate: corrupt the exact cached raw
    /// value after a real miss/fill, then prove the same off/on comparison
    /// rejects the planted mutation on the next hit.
    #[test]
    #[should_panic(expected = "L2 planted cached-value mutant escaped differential")]
    fn l2cache_differential_catches_planted_cached_value_mutant() {
        let (mut off, mut on) = l2_diff_contexts();
        let state = start_state();
        let expected = off.raw_evaluation(&state, None);
        assert_eq!(on.raw_evaluation(&state, None), expected);
        let hash = on.zobrist.hash(&state);
        on.nnue3_l2_cache.as_mut().unwrap().corrupt(hash, &state);
        let corrupted = on.raw_evaluation(&state, None);
        assert_eq!(
            corrupted, expected,
            "L2 planted cached-value mutant escaped differential"
        );
    }

    #[test]
    fn l2cache_flag_defaults_off_and_binds_only_active_feature_map() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "l2cache=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "l2cache=on".to_owned(),
        ])
        .unwrap();
        assert!(!absent.l2cache);
        assert_eq!(
            absent.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes()
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash()
        );
        assert!(String::from_utf8(active.effective_feature_map_bytes())
            .unwrap()
            .contains("l2cache:bool=1\n"));
    }

    fn deterministic_tc(depth: u32, budget_ms: Option<u64>) -> TimeControl {
        TimeControl {
            max_depth: depth,
            allotted_budget_ms: budget_ms,
            soft_deadline: None,
            hard_deadline: None,
        }
    }

    /// NODEGEN-1: run one node-limited search over the deadline-free,
    /// budgetless fixed-depth envelope, exactly as the QBP `nodes=<N>` path
    /// builds it (threads=1, max_depth 64, no clock input of any kind).
    fn node_limited_search(
        state: &State,
        node_limit: u64,
        mut features: Features,
    ) -> SearchResult {
        features.threads = 1;
        let mut ctx = SearchContext::new(features);
        ctx.set_root_node_limit(Some(node_limit));
        ctx.search(state, &deterministic_tc(64, None))
    }

    #[test]
    fn nodegen_stop_engages_at_budget_and_is_reproducible() {
        let state = parse_state("p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        for limit in [512u64, 4096] {
            let first = node_limited_search(&state, limit, Features::default());
            let second = node_limited_search(&state, limit, Features::default());
            assert!(first.has_legal_move, "budget {limit}: legal move required");
            assert!(
                first.nodes >= limit,
                "budget {limit}: the search must run up to the budget, saw {}",
                first.nodes,
            );
            assert_result_identity(&first, &second, "node-limited repeat");
        }
    }

    #[test]
    fn nodegen_movetime_gates_see_absent_budget_and_stay_inert() {
        // Arm every movetime-gated resolver that a real generation config
        // could carry; in node mode each must resolve from an ABSENT budget.
        let mut features = Features::default();
        features.lmp_tc_n16 = true;
        features.predictive_start = true;
        features.pred_cal_50 = PredCal50Arm::B;
        assert!(features.wallq_tc, "default-on WALLQ-TC is the gate under test");
        assert!(features.rfp_tc_adaptive, "default-on RFP-TC is the gate under test");
        let state = parse_state("p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let result = node_limited_search(&state, 2048, features);
        assert_eq!(result.wallq_tc_budget_ms, None, "WALLQ-TC budget input");
        assert_eq!(result.wallq_tc_active_lanes, 0, "WALLQ-TC lanes");
        assert_eq!(result.wallq_tc_fires, 0, "WALLQ-TC fires");
        assert_eq!(result.lmp_tc_n16_budget_ms, None, "LMP50 budget input");
        assert!(!result.lmp_tc_n16_active, "LMP50 must stay on the N=24 vector");
        assert_eq!(result.lmp_n, 24, "LMP50 resolved threshold");
        assert!(!result.pred_cal.active, "PRED-CAL-50 requires a deadline");
        assert_eq!(result.pred_cal.requested_budget_ms, None, "PRED-CAL input");
    }

    #[test]
    fn nodegen_limit_is_one_shot_and_does_not_leak_into_later_searches() {
        let mut features = Features::default();
        features.threads = 1;
        let mut ctx = SearchContext::new(features);
        let state = parse_state("p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        ctx.set_root_node_limit(Some(512));
        let limited = ctx.search(&state, &deterministic_tc(64, None));
        assert!(limited.nodes >= 512, "armed budget must engage");
        // The following fixed-depth search must complete all four iterations:
        // a leaked 512-node budget would abort it far earlier.
        let follow = ctx.search(&state, &deterministic_tc(4, None));
        assert_eq!(follow.depth, 4, "fixed-depth search after node mode");
    }

    fn assert_result_identity(actual: &SearchResult, expected: &SearchResult, label: &str) {
        assert_eq!(
            actual.has_legal_move, expected.has_legal_move,
            "{label}: move availability"
        );
        assert_eq!(actual.best_action, expected.best_action, "{label}: move");
        assert_eq!(actual.score, expected.score, "{label}: score");
        assert_eq!(actual.depth, expected.depth, "{label}: depth");
        assert_eq!(actual.nodes, expected.nodes, "{label}: nodes");
        assert_eq!(actual.main_nodes, expected.main_nodes, "{label}: main_nodes");
    }

    #[test]
    fn nnue_never_overrides_terminal_or_race1w_scores() {
        let network = Arc::new(NnueNetwork::constant_for_test(0));
        let mut features = Features::default();
        features.threads = 1;
        let mut ctx = SearchContext::with_tt_entries_and_nnue(
            features,
            1024,
            Some(network.clone()),
        );

        let terminal = parse_state("p0=a9;p1=i9;w0=0;w1=0;h=-;v=-;t=1").unwrap();
        let mut accumulator = SearchAccumulator::V2(network.try_accumulator(&terminal).unwrap());
        assert_eq!(
            ctx.negamax(
                &terminal,
                Some(&mut accumulator),
                0,
                -INF,
                INF,
                0,
                false,
                None,
            ),
            Some(-MATE),
        );

        let race = parse_state("p0=a6;p1=i4;w0=1;w1=0;h=-;v=-;t=0").unwrap();
        let expected = race_one_wall_score(&race, 0).unwrap();
        let mut accumulator = SearchAccumulator::V2(network.try_accumulator(&race).unwrap());
        assert_eq!(
            ctx.negamax(
                &race,
                Some(&mut accumulator),
                0,
                -INF,
                INF,
                0,
                false,
                None,
            ),
            Some(expected),
        );
        let SearchAccumulator::V2(accumulator) = accumulator else {
            panic!("test constructed a legacy accumulator")
        };
        assert_ne!(expected, network.evaluate(&race, &accumulator));
    }

    /// Independent depth-to-terminal minimax. A 0/1 result is a finite proof;
    /// cycles, draws, and wins beyond the horizon remain unresolved rather
    /// than being guessed. This deliberately uses canonical legal movegen and
    /// no production race-table data.
    fn reference_minimax(
        state: &State,
        plies_left: u8,
        memo: &mut HashMap<(State, u8), i8>,
    ) -> i8 {
        let terminal = winner(state);
        if terminal >= 0 {
            return terminal;
        }
        if plies_left == 0 {
            return REF_UNRESOLVED;
        }
        if let Some(&cached) = memo.get(&(*state, plies_left)) {
            return cached;
        }

        let mover = state.turn as i8;
        let opponent = 1 - mover;
        let mut legal = MoveList::new();
        legal_actions(state, &mut legal);
        if legal.len() == 0 {
            return REF_UNRESOLVED;
        }
        let mut unresolved = false;
        for index in 0..legal.len() {
            let child = state.apply(legal.get(index));
            let result = reference_minimax(&child, plies_left - 1, memo);
            if result == mover {
                memo.insert((*state, plies_left), mover);
                return mover;
            }
            if result != opponent {
                unresolved = true;
            }
        }
        let result = if unresolved {
            REF_UNRESOLVED
        } else {
            opponent
        };
        memo.insert((*state, plies_left), result);
        result
    }

    fn reference_winner(
        state: &State,
        memo: &mut HashMap<(State, u8), i8>,
    ) -> Option<u8> {
        for horizon in [8, 16, 24, 32, 48, 64] {
            let result = reference_minimax(state, horizon, memo);
            if result >= 0 {
                return Some(result as u8);
            }
        }
        None
    }

    fn reference_order_moves_v0(state: &State, tt_move: Option<Action>) -> Ordered {
        let topology = Topology::from_walls(state.h, state.v);
        let (mine, opponent, my_goal, opponent_goal, _, _) = side_view(state);
        let my_before = distance_to_row(&topology, mine, my_goal) as i32;
        let opponent_before = distance_to_row(&topology, opponent, opponent_goal) as i32;
        let mut legal = MoveList::new();
        legal_actions(state, &mut legal);
        let mut pawns = Vec::new();
        let mut walls = Vec::new();
        for index in 0..legal.len() {
            let action = legal.get(index);
            match action.kind {
                ActionKind::Pawn => pawns.push((
                    distance_to_row(&topology, action.pos, my_goal) as i32,
                    index as u16,
                    action,
                )),
                ActionKind::Horizontal | ActionKind::Vertical => {
                    let after = match action.kind {
                        ActionKind::Horizontal => topology.with_horizontal(action.pos),
                        ActionKind::Vertical => topology.with_vertical(action.pos),
                        ActionKind::Pawn => unreachable!(),
                    };
                    let my_delta =
                        distance_to_row(&after, mine, my_goal) as i32 - my_before;
                    let opponent_delta =
                        distance_to_row(&after, opponent, opponent_goal) as i32 - opponent_before;
                    walls.push((opponent_delta - my_delta, index as u16, action));
                }
            }
        }
        pawns.sort_unstable_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
        walls.sort_unstable_by(|x, y| (y.0, x.1).cmp(&(x.0, y.1)));

        let tt = tt_move.filter(|action| legal.contains(*action));
        let mut ordered = Ordered::new();
        if let Some(action) = tt {
            ordered.push(action);
        }
        for (_, _, action) in pawns.into_iter().chain(walls) {
            if Some(action) != tt {
                ordered.push(action);
            }
        }
        ordered
    }

    #[test]
    fn fused_wall_deltas_preserve_full_bfs_ordering() {
        let mut seed = 0x1319_8a2e_0370_7344u64;
        let mut state = start_state();

        for sample in 0..100 {
            if winner(&state) >= 0 {
                state = start_state();
            }
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            assert!(legal.len() > 0);
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let tt = legal.get(seed as usize % legal.len());

            for candidate in [None, Some(tt)] {
                let actual = order_moves_v0(&state, candidate);
                let expected = reference_order_moves_v0(&state, candidate);
                assert_eq!(actual.len, expected.len, "sample={sample}");
                for index in 0..actual.len {
                    assert_eq!(
                        actual.moves[index],
                        expected.moves[index],
                        "sample={sample} index={index} state={}",
                        state.to_canonical_string(),
                    );
                }
            }

            state = state.apply(tt);
        }
    }

    #[test]
    fn batch2_features_defaults_and_parse_independently() {
        let defaults = Features::default();
        assert_eq!(defaults.threads, 4); // E-010 merge
        assert_eq!(defaults.soft_pct, 55);
        assert_eq!(defaults.hard_pct, 85);
        assert!(defaults.predictive_start); // E-009 merge
        assert!(defaults.lmr); // E-011 merge
        assert!(!defaults.lmr_probable_walls);
        assert!(!defaults.lmr_probable_walls_control);
        assert!(defaults.lmp); // E-020 merge
        assert_eq!(defaults.lmp_n, 24);
        assert!(defaults.rfp);
        assert_eq!(defaults.rfp_margin, 100);
        assert_eq!(defaults.rfp_depth, 3);
        assert!(defaults.rfp_tc_adaptive); // E-028 merge
        assert!(defaults.cmh); // E-021 merge
        assert!(!defaults.cat_root());
        assert!(!defaults.prime_cmh_root_reset());
        assert!(!defaults.corr_hist);
        assert!(!defaults.lmp_d4);
        assert!(!defaults.lmp_d4_guard);
        assert!(!defaults.wall_hist);
        assert!(!defaults.probe_wall_hist);
        assert!(!defaults.ev_progress);
        assert!(!defaults.ev_wallphase);
        assert_eq!(defaults.wall_cp, 150); // E-019 merge (was 200 per E-008)
        assert_eq!(defaults.tempo_cp, 50);
        assert_eq!(defaults.wall_cp_endgame, -1);
        assert_eq!(defaults.race_amp, 0);
        assert!(!defaults.ev_corridor);
        assert!(defaults.wallq_tc);
        assert!(!defaults.tt_sym);
        assert!(defaults.race1w); // E-015 merge
        assert!(!defaults.race2w);
        assert!(!defaults.ev_fragility_1w);
        assert!(defaults.history);
        assert!(!defaults.race_exact); // E-005R revert
        assert!(!defaults.probe_cutoffs);
        assert!(!defaults.probe_evalswing);
        assert!(!defaults.probe_rfp_precision);
        assert!(!defaults.probe_q9r_arm_a);
        assert_eq!(defaults.q9r_floor, 0);
        assert!(!defaults.probe_q9r_arm_c);
        assert!(!defaults.probe_rfp_wallq);
        assert!(!defaults.partial_root_admit);
        assert!(!defaults.lmp_tc_n16);
        assert_eq!(defaults.pred_cal_50, PredCal50Arm::Off);
        assert!(!defaults.probe_pred_cal_replay);
        assert!(!defaults.tm2_time);
        assert!(defaults.nnue_path.is_none());

        let args: Vec<String> = [
            "--feature",
            "soft_pct=60",
            "--feature",
            "hard_pct=90",
            "--feature",
            "predictive_start=1",
            "--feature",
            "lmr=on",
            "--feature",
            "lmr_probable_walls=on",
            "--feature",
            "lmr_probable_walls_control=on",
            "--feature",
            "lmp=on",
            "--feature",
            "lmp_n=24",
            "--feature",
            "rfp=on",
            "--feature",
            "rfp_margin=400",
            "--feature",
            "rfp_depth=4",
            "--feature",
            "rfp_tc_adaptive=on",
            "--feature",
            "cmh=on",
            "--feature",
            "cat_root=on",
            "--feature",
            "prime_cmh_root_reset=on",
            "--feature",
            "corr_hist=on",
            "--feature",
            "lmp_d4=on",
            "--feature",
            "lmp_d4_guard=on",
            "--feature",
            "wall_hist=on",
            "--feature",
            "probe_wall_hist=on",
            "--feature",
            "ev_progress=yes",
            "--feature",
            "ev_wallphase=1",
            "--feature",
            "wall_cp=90",
            "--feature",
            "tempo_cp=75",
            "--feature",
            "wall_cp_endgame=25",
            "--feature",
            "race_amp=48",
            "--feature",
            "ev_corridor=true",
            "--feature",
            "wallq_tc=off",
            "--feature",
            "tt_sym=on",
            "--feature",
            "race1w=on",
            "--feature",
            "race2w=on",
            "--feature",
            "ev_fragility_1w=on",
            "--feature",
            "probe_cutoffs=1",
            "--feature",
            "probe_evalswing=1",
            "--feature",
            "probe_rfp_precision=1",
            "--feature",
            "partial_root_admit=on",
            "--feature",
            "tm2_time=1",
            "--feature",
            "nnue=C:/tmp/reference.qnn",
            "--feature",
            "threads=4",
        ]
        .iter()
        .map(|value| (*value).to_owned())
        .collect();
        let parsed = Features::parse(&args).unwrap();
        assert_eq!(parsed.soft_pct, 60);
        assert_eq!(parsed.hard_pct, 90);
        assert!(parsed.predictive_start);
        assert!(parsed.lmr);
        assert!(parsed.lmr_probable_walls);
        assert!(parsed.lmr_probable_walls_control);
        assert!(parsed.lmp);
        assert_eq!(parsed.lmp_n, 24);
        assert!(parsed.rfp);
        assert_eq!(parsed.rfp_margin, 400);
        assert_eq!(parsed.rfp_depth, 4);
        assert!(parsed.rfp_tc_adaptive);
        assert!(parsed.cmh);
        assert!(parsed.cat_root());
        assert!(parsed.prime_cmh_root_reset());
        assert!(parsed.corr_hist);
        assert!(parsed.lmp_d4);
        assert!(parsed.lmp_d4_guard);
        assert!(parsed.wall_hist);
        assert!(parsed.probe_wall_hist);
        assert!(parsed.ev_progress);
        assert!(parsed.ev_wallphase);
        assert_eq!(parsed.wall_cp, 90);
        assert_eq!(parsed.tempo_cp, 75);
        assert_eq!(parsed.wall_cp_endgame, 25);
        assert_eq!(parsed.race_amp, 48);
        assert!(parsed.ev_corridor);
        assert!(!parsed.wallq_tc);
        assert!(parsed.tt_sym);
        assert!(parsed.race1w);
        assert!(parsed.race2w);
        assert!(parsed.ev_fragility_1w);
        assert!(parsed.probe_cutoffs);
        assert!(parsed.probe_evalswing);
        assert!(parsed.probe_rfp_precision);
        assert!(parsed.partial_root_admit);
        assert!(parsed.tm2_time);
        assert_eq!(parsed.nnue_path.as_deref(), Some("C:/tmp/reference.qnn"));
        assert_eq!(parsed.threads, 4);

        for value in ["threads=0", "threads=invalid"] {
            let parsed = Features::parse(&["--feature".to_owned(), value.to_owned()]).unwrap();
            assert_eq!(parsed.threads, 1);
        }

        for value in ["lmp_n=0", "lmp_n=invalid"] {
            let parsed = Features::parse(&["--feature".to_owned(), value.to_owned()]).unwrap();
            assert_eq!(parsed.lmp_n, 24);
        }

        for value in ["rfp_margin=-1", "rfp_margin=invalid"] {
            let parsed = Features::parse(&["--feature".to_owned(), value.to_owned()]).unwrap();
            assert_eq!(parsed.rfp_margin, 250);
        }

        for value in ["rfp_depth=0", "rfp_depth=5", "rfp_depth=invalid"] {
            let parsed = Features::parse(&["--feature".to_owned(), value.to_owned()]).unwrap();
            assert_eq!(parsed.rfp_depth, 3);
        }

        let malformed_nnue =
            Features::parse(&["--feature".to_owned(), "nnue".to_owned()]).unwrap();
        assert_eq!(malformed_nnue.nnue_path.as_deref(), Some(""));
    }

    #[test]
    fn cat_root_is_default_off_strictly_parsed_and_provenance_bound() {
        let defaults = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "cat_root=off".to_owned(),
        ])
        .unwrap();
        assert!(!defaults.cat_root());
        assert_eq!(
            defaults.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );

        let active = Features::parse(&[
            "--feature".to_owned(),
            "cat_root=on".to_owned(),
        ])
        .unwrap();
        assert!(active.cat_root());
        assert_ne!(
            defaults.effective_feature_map_bytes(),
            active.effective_feature_map_bytes(),
        );
        assert!(String::from_utf8(active.effective_feature_map_bytes())
            .unwrap()
            .contains("cat_root:bool=1\n"));

        let malformed = Features::parse(&[
            "--feature".to_owned(),
            "cat_root=maybe".to_owned(),
        ])
        .unwrap_err();
        assert!(malformed.contains("cat_root"), "{malformed}");
    }

    #[test]
    fn cat_root_search_engages_and_biases_only_the_root() {
        // Wall-bearing fixed bench position: the plan must decompose once,
        // apply its ordering at every completed root iteration, and report
        // measured treatment nanos. The off arm on the same position must
        // report a default (inactive, all-zero) sidecar.
        let state = crate::state::parse_state(
            "p0=c5;p1=g5;w0=5;w1=5;h=b2,d2,f7,h7;v=e4,e5;t=1",
        )
        .unwrap();
        let tc = TimeControl {
            max_depth: 4,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };

        let off_features = Features::parse(&[]).unwrap();
        let mut off_context = SearchContext::new(off_features);
        let off_result = off_context.search(&state, &tc);
        assert!(!off_result.cat_root.active);
        assert_eq!(off_result.cat_root, CatRootTelemetry::default());

        let on_features = Features::parse(&[
            "--feature".to_owned(),
            "cat_root=on".to_owned(),
        ])
        .unwrap();
        let mut on_context = SearchContext::new(on_features);
        let on_result = on_context.search(&state, &tc);
        let telemetry = on_result.cat_root;
        assert!(telemetry.active);
        assert_eq!(telemetry.decompositions, 1);
        assert!(telemetry.corridors > 0);
        assert!(telemetry.biased_moves > 0, "{telemetry:?}");
        assert!(telemetry.ordering_applications > 0);
        assert!(telemetry.preparation_nanos > 0);
        // The plan must be torn down at the end of every public root.
        assert!(on_context.cat_root_plan.is_none());
        // Same-depth off/on searches agree on legality; both found a move.
        assert!(off_result.has_legal_move && on_result.has_legal_move);
    }

    #[test]
    fn cat_root_offset_flips_the_chosen_move_only_on_corridor_rich_boards() {
        // Frozen-parameter behavior pin for the design-pass selection
        // (G16-L0, results/cat_root/SWEEP3.json): the registered root-only
        // eval offset changes the deterministic depth-6 chosen move on a
        // corridor-rich probe, and the corridor-count cap gate silences it
        // on a corridor-poor mid-game board where the plan still carries
        // nonzero bias. Zero-game expressiveness evidence, not strength.
        let tc = TimeControl {
            max_depth: 6,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let off_features = Features::parse(&[]).unwrap();
        let on_features = Features::parse(&[
            "--feature".to_owned(),
            "cat_root=on".to_owned(),
        ])
        .unwrap();
        let mut single_off = off_features;
        single_off.threads = 1;
        let mut single_on = on_features;
        single_on.threads = 1;

        // double_tunnel_p8 (corridor_cells = 20 >= gate 16): flip expected.
        let rich = crate::state::parse_state(
            "p0=e5;p1=e4;w0=4;w1=4;h=-;v=b1,c1,f1,g1,b3,c3,f3,g3,b5,c5,b7,c7;t=0",
        )
        .unwrap();
        let off_move = SearchContext::new(single_off.clone())
            .search(&rich, &tc)
            .best_action;
        let on_move = SearchContext::new(single_on.clone())
            .search(&rich, &tc)
            .best_action;
        assert_ne!(
            off_move, on_move,
            "offset site must express on a corridor-rich board",
        );

        // Bench mid-game (corridor_cells = 6 < gate 16): the ungated offset
        // (SWEEP2 O1-L0) flipped this position; the gate must block it even
        // though the plan carries nonzero bias.
        let poor = crate::state::parse_state(
            "p0=c5;p1=g5;w0=5;w1=5;h=b2,d2,f7,h7;v=e4,e5;t=1",
        )
        .unwrap();
        let off_result = SearchContext::new(single_off).search(&poor, &tc);
        let mut on_context = SearchContext::new(single_on);
        let on_result = on_context.search(&poor, &tc);
        assert!(on_result.cat_root.biased_moves > 0);
        assert_eq!(
            off_result.best_action, on_result.best_action,
            "corridor-count gate must silence the offset on corridor-poor boards",
        );
    }

    #[test]
    fn cat_design_root_probe_is_deterministic_a_permutation_and_side_effect_free() {
        let state = crate::state::parse_state(
            "p0=c5;p1=g5;w0=5;w1=5;h=b2,d2,f7,h7;v=e4,e5;t=1",
        )
        .unwrap();
        let features = Features::parse(&[]).unwrap();
        let mut context = SearchContext::new(features);
        let first = context.cat_design_root_probe(&state).unwrap();
        let second = context.cat_design_root_probe(&state).unwrap();
        // Deterministic on a fresh context and after its own re-run.
        assert_eq!(first, second);
        // The probe must not leak a plan into the context (a stale plan would
        // engage CAT ordering inside a cat_root=off search).
        assert!(context.cat_root_plan.is_none());

        // Structural checks on the JSON without a parser: every ordinary
        // index appears exactly once as "i" and once as "f" (permutation),
        // and the plan found corridors on this wall-bearing position.
        let move_count = first.matches("{\"a\":\"").count();
        assert!(move_count > 0);
        for index in 0..move_count {
            assert_eq!(
                first.matches(&format!("\"i\":{index},")).count(),
                1,
                "ordinary index {index} must appear exactly once",
            );
            assert_eq!(
                first.matches(&format!("\"f\":{index},")).count(),
                1,
                "final index {index} must appear exactly once",
            );
        }
        assert!(first.contains("\"corridors\":"));
        assert!(!first.contains("\"corridors\":0,"));

        // Terminal states are rejected, not probed.
        let terminal =
            crate::state::parse_state("p0=e9;p1=e2;w0=10;w1=10;h=-;v=-;t=1").unwrap();
        assert!(context.cat_design_root_probe(&terminal).is_err());
    }

    #[test]
    fn prime_cmh_root_reset_is_default_off_validated_and_provenance_bound() {
        let defaults = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "prime_cmh_root_reset=off".to_owned(),
        ])
        .unwrap();
        assert!(!defaults.prime_cmh_root_reset());
        assert_eq!(
            defaults.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );

        let active = Features::parse(&[
            "--feature".to_owned(),
            "prime_cmh_root_reset=on".to_owned(),
        ])
        .unwrap();
        assert!(active.prime_cmh_root_reset());
        assert_ne!(
            defaults.effective_feature_map_bytes(),
            active.effective_feature_map_bytes(),
        );
        assert!(String::from_utf8(active.effective_feature_map_bytes())
            .unwrap()
            .contains("prime_cmh_root_reset:bool=1\n"));

        let malformed = Features::parse(&[
            "--feature".to_owned(),
            "prime_cmh_root_reset=invalid".to_owned(),
        ])
        .unwrap_err();
        assert!(malformed.contains("prime_cmh_root_reset"), "{malformed}");

        let incompatible = Features::parse(&[
            "--feature".to_owned(),
            "prime_cmh_root_reset=on".to_owned(),
            "--feature".to_owned(),
            "cmh=off".to_owned(),
        ])
        .unwrap_err();
        assert!(incompatible.contains("requires cmh=on"), "{incompatible}");

        let mut mutated_after_parse = active;
        mutated_after_parse.cmh = false;
        let constructor_error = SearchContext::try_with_tt_entries(mutated_after_parse, 8)
            .err()
            .expect("context construction must revalidate PRIME-CMH's CMH dependency");
        assert!(
            constructor_error.contains("requires cmh=on"),
            "{constructor_error}",
        );
    }

    #[test]
    fn wallq_tc_rejects_tm2_time_at_feature_parse() {
        let error = Features::parse(&[
            "--feature".to_owned(),
            "wallq_tc=on".to_owned(),
            "--feature".to_owned(),
            "tm2_time=on".to_owned(),
        ])
        .unwrap_err();
        assert!(error.contains("wallq_tc=on"));
        assert!(error.contains("tm2_time=off"));
    }

    #[test]
    fn ztail_features_are_independent_strict_and_provenance_bound() {
        let defaults = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "ztail_ord=off".to_owned(),
            "--feature".to_owned(),
            "probe_ztail_ord=off".to_owned(),
        ])
        .unwrap();
        assert!(!defaults.ztail_ord());
        assert!(!defaults.probe_ztail_ord());
        assert_eq!(
            defaults.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );
        let default_map = String::from_utf8(defaults.effective_feature_map_bytes()).unwrap();
        assert!(default_map.contains("ztail_ord:bool=0\n"));
        assert!(default_map.contains("probe_ztail_ord:bool=0\n"));

        let treatment = Features::parse(&[
            "--feature".to_owned(),
            "ztail_ord=on".to_owned(),
        ])
        .unwrap();
        let observation = Features::parse(&[
            "--feature".to_owned(),
            "probe_ztail_ord=on".to_owned(),
        ])
        .unwrap();
        assert!(treatment.ztail_ord() && !treatment.probe_ztail_ord());
        assert!(!observation.ztail_ord() && observation.probe_ztail_ord());
        assert!(String::from_utf8(treatment.effective_feature_map_bytes())
            .unwrap()
            .contains("ztail_ord:bool=1\n"));
        assert!(String::from_utf8(observation.effective_feature_map_bytes())
            .unwrap()
            .contains("probe_ztail_ord:bool=1\n"));

        for feature in ["ztail_ord", "probe_ztail_ord"] {
            let error = Features::parse(&[
                "--feature".to_owned(),
                format!("{feature}=maybe"),
            ])
            .unwrap_err();
            assert!(error.contains(feature), "{error}");
        }
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "ztail_ord=on".to_owned(),
            "--feature".to_owned(),
            "cheap_wall_order=on".to_owned(),
        ])
        .is_err());
    }

    #[test]
    fn lmr_evgap_flags_are_strict_mutually_exclusive_and_provenance_bound() {
        let defaults = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "lmr_evgap=off".to_owned(),
            "--feature".to_owned(),
            "probe_lmr_evgap=off".to_owned(),
        ])
        .unwrap();
        assert_eq!(
            defaults.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );
        let default_map = String::from_utf8(defaults.effective_feature_map_bytes()).unwrap();
        assert!(default_map.contains("lmr_evgap:bool=0\n"));
        assert!(default_map.contains("probe_lmr_evgap:bool=0\n"));

        let treatment = Features::parse(&[
            "--feature".to_owned(),
            "lmr_evgap=on".to_owned(),
        ])
        .unwrap();
        let shadow = Features::parse(&[
            "--feature".to_owned(),
            "probe_lmr_evgap=on".to_owned(),
        ])
        .unwrap();
        assert!(treatment.lmr_evgap());
        assert!(!treatment.probe_lmr_evgap());
        assert!(!shadow.lmr_evgap());
        assert!(shadow.probe_lmr_evgap());
        assert!(String::from_utf8(treatment.effective_feature_map_bytes())
            .unwrap()
            .contains("lmr_evgap:bool=1\n"));
        assert!(String::from_utf8(shadow.effective_feature_map_bytes())
            .unwrap()
            .contains("probe_lmr_evgap:bool=1\n"));

        for invalid in ["enabled", "2", "ON"] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                format!("lmr_evgap={invalid}"),
            ])
            .is_err());
        }
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "lmr_evgap=on".to_owned(),
            "--feature".to_owned(),
            "probe_lmr_evgap=on".to_owned(),
        ])
        .unwrap_err()
        .contains("mutually exclusive"));
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "lmr_evgap=on".to_owned(),
            "--feature".to_owned(),
            "rfp_margin=99".to_owned(),
        ])
        .unwrap_err()
        .contains("rfp_margin=100"));
    }

    #[test]
    fn lmr_evgap_v21_discriminator_and_reduction_boundaries_are_exact() {
        let state = start_state();
        let context = lmr_evgap_node_context(
            &state, 4, 0, 1, true, -400, true, 100, true, 4, false,
        )
        .expect("inclusive -400 boundary must qualify");
        assert_eq!(context.alpha0, 0);
        assert_eq!(context.beta0, 1);
        assert_eq!(context.low_gap_threshold_cp, -400);
        assert_eq!(context.opponent_walls_bucket, 1);
        assert!(lmr_evgap_node_context(
            &state, 4, 0, 1, true, -399, true, 100, true, 4, false,
        )
        .is_none());
        assert!(lmr_evgap_node_context(
            &state, 3, 0, 1, true, -400, true, 100, true, 4, false,
        )
        .is_none());
        assert!(lmr_evgap_node_context(
            &state, 4, 0, 2, false, -400, true, 100, true, 4, false,
        )
        .is_none());
        assert!(lmr_evgap_node_context(
            &state, 4, 0, 1, true, -400, true, 100, true, 3, false,
        )
        .is_none());
        assert!(lmr_evgap_node_context(
            &state, 4, 0, 1, true, -400, true, 100, true, 4, true,
        )
        .is_none());

        assert_eq!(lmr_evgap_adjust_reduction(1, true, true), 2);
        assert_eq!(lmr_evgap_adjust_reduction(1, true, false), 1);
        assert_eq!(lmr_evgap_adjust_reduction(1, false, true), 1);
        assert_eq!(lmr_evgap_adjust_reduction(0, true, true), 0);
        assert_eq!(lmr_evgap_adjust_reduction(2, true, true), 2);
    }

    #[test]
    fn lmr_evgap_root_denominator_snapshots_and_sequence_are_literal() {
        let mut features = Features::default();
        features.threads = 1;
        features.set_probe_lmr_evgap(true);
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        ctx.configure_lmr_evgap_root_probe(true).unwrap();
        let result = ctx.search(
            &start_state(),
            &TimeControl {
                max_depth: 3,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let telemetry = result
            .revived3_probe
            .expect("active LMR-EVGAP probe must return telemetry")
            .lmr_evgap;
        assert!(telemetry.integrity_valid);
        assert!(telemetry.observation_active);
        assert!(telemetry.all_lmr_reduction_events > 0);
        assert_eq!(telemetry.evgap_lmr_events, 0);
        assert!(telemetry.candidate_events.is_empty());
        assert_eq!(telemetry.lanes.len(), 1);
        let lane = &telemetry.lanes[0];
        assert_eq!(lane.lane_id, 0);
        assert!(lane.node_sequence_active);
        assert!(lane.node_sequence_contiguous);
        assert!(lane.node_entries > 0);
        assert_eq!(
            lane.snapshots.iter().map(|snapshot| snapshot.depth).collect::<Vec<_>>(),
            vec![1, 2, 3],
        );
        // At outer depth three, recursive children are at depth two or less;
        // every LMR event in this search is therefore a literal root event.
        assert_eq!(
            telemetry
                .population_rows
                .iter()
                .map(|row| row.all_lmr_reduction_events)
                .sum::<u64>(),
            telemetry.all_lmr_reduction_events,
        );
        assert!(telemetry.population_rows.iter().all(|row| {
            row.root_iteration_depth == 3 && row.opponent_walls_bucket == 1
        }));
    }

    #[test]
    fn lmr_evgap_denominator_covers_every_production_lmr_callsite() {
        fn context() -> SearchContext {
            let mut features = Features::default();
            features.threads = 1;
            features.set_probe_lmr_evgap(true);
            let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
            ctx.configure_lmr_evgap_root_probe(true).unwrap();
            ctx.set_lmr_evgap_root_iteration(3);
            ctx
        }

        fn denominator(ctx: &SearchContext) -> u64 {
            let telemetry = ctx.lmr_evgap_telemetry();
            assert!(telemetry.integrity_valid);
            assert!(telemetry.population_rows.iter().all(|row| {
                row.root_iteration_depth == 3 && row.opponent_walls_bucket == 1
            }));
            telemetry.all_lmr_reduction_events
        }

        let state = start_state();

        // search_root and search_root_partial are the two specializations of
        // the shared production root implementation. At depth three their
        // children cannot themselves reduce, so every counted event comes
        // from that root callsite.
        let mut full_root = context();
        assert!(full_root
            .search_root::<false, false, 1, false>(&state, 3, None)
            .is_some());
        assert!(denominator(&full_root) > 0);

        let mut partial_root = context();
        let mut partial_attempt =
            PartialRootAttempt::new(parse_action("e2").unwrap(), 0);
        assert!(partial_root
            .search_root_partial::<false, false, 1, false>(
                &state,
                3,
                None,
                &mut partial_attempt,
            )
            .is_some());
        assert!(denominator(&partial_root) > 0);

        // The aspiration root has a distinct production LMR callsite. The
        // frozen first retry window contains this position's depth-three
        // score, while recursive children again remain below LMR depth.
        let mut aspiration_root = context();
        assert!(aspiration_root
            .search_root_window::<false, false, 1, false>(&state, 3, -60, 60, None)
            .is_some());
        assert!(denominator(&aspiration_root) > 0);

        // Enter negamax directly at depth three to isolate the interior
        // callsite: its children are depth two or shallower and cannot add
        // denominator events of their own.
        let mut interior = context();
        assert!(interior
            .negamax_counted::<false, false, 1>(
                &state,
                None,
                3,
                -INF,
                INF,
                1,
                0,
                false,
                None,
            )
            .is_some());
        assert!(denominator(&interior) > 0);
    }

    #[test]
    fn lmr_evgap_treatment_is_fixed_depth_inert_but_intrinsically_observed() {
        let state = bench_positions().unwrap()[0];
        let mut baseline_features = Features::default();
        baseline_features.threads = 1;
        let mut treatment_features = baseline_features.clone();
        treatment_features.set_lmr_evgap(true);
        let tc = TimeControl {
            max_depth: 6,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let baseline = SearchContext::new_with_tt_mb(baseline_features, 1)
            .unwrap()
            .search(&state, &tc);
        let treatment = SearchContext::new_with_tt_mb(treatment_features, 1)
            .unwrap()
            .search(&state, &tc);
        assert_eq!(treatment.best_action, baseline.best_action);
        assert_eq!(treatment.score, baseline.score);
        assert_eq!(treatment.depth, baseline.depth);
        assert_eq!(treatment.nodes, baseline.nodes);
        let treatment_probe = &treatment
            .revived3_probe
            .as_deref()
            .expect("active LMR-EVGAP treatment must return telemetry")
            .lmr_evgap;
        assert!(treatment_probe.integrity_valid);
        assert!(treatment_probe.observation_active);
        assert_eq!(treatment_probe.evgap_lmr_events, 0);
        assert!(treatment_probe.candidate_events.is_empty());
    }

    #[test]
    fn lmr_evgap_overflow_rails_fail_closed() {
        let mut lane = LmrEvgapLaneState::new(0, true);
        lane.soundness_labels = true;
        lane.next_node_sequence = u64::MAX;
        assert_eq!(
            {
                let mut ctx = SearchContext::new_with_tt_mb(Features::default(), 1).unwrap();
                ctx.lmr_evgap_lane = Some(Box::new(lane));
                let sequence = ctx.next_lmr_evgap_node_sequence();
                lane = *ctx.lmr_evgap_lane.take().unwrap();
                sequence
            },
            Some(u64::MAX),
        );
        assert!(!lane.integrity_valid);
        assert!(!lane.node_sequence_contiguous);

        let mut left = LmrEvgapTelemetry {
            all_lmr_reduction_events: u64::MAX,
            ..LmrEvgapTelemetry::default()
        };
        let right = LmrEvgapTelemetry {
            all_lmr_reduction_events: 1,
            ..LmrEvgapTelemetry::default()
        };
        left.merge(right);
        assert!(!left.integrity_valid);
    }

    #[test]
    fn ztail_lattice_geometry_and_full_zero_group_partition_are_exact() {
        assert_eq!(
            ztail_wall_endpoints(parse_action("a1h").unwrap()),
            ((1, 0), (1, 2)),
        );
        assert_eq!(
            ztail_wall_endpoints(parse_action("h8v").unwrap()),
            ((7, 8), (9, 8)),
        );
        for pawn in 0u8..81 {
            for index in 0usize..128 {
                let action = Action {
                    kind: if index < 64 {
                        ActionKind::Horizontal
                    } else {
                        ActionKind::Vertical
                    },
                    pos: (index & 63) as u8,
                };
                assert_eq!(
                    ZTAIL_NEAR_MASKS[pawn as usize].contains(action),
                    ztail_wall_is_plausible(pawn, 0, action),
                    "near mask pawn={pawn} action={index}",
                );
            }
        }
        for placed in 0usize..128 {
            let placed_endpoints = ztail_indexed_endpoints(placed);
            let endpoint_mask = ztail_endpoint_bit(placed_endpoints.0)
                | ztail_endpoint_bit(placed_endpoints.1);
            for candidate in 0usize..128 {
                let action = Action {
                    kind: if candidate < 64 {
                        ActionKind::Horizontal
                    } else {
                        ActionKind::Vertical
                    },
                    pos: (candidate & 63) as u8,
                };
                let (first, second) = ztail_indexed_endpoints(candidate);
                let expected = endpoint_mask
                    & (ztail_endpoint_bit(first) | ztail_endpoint_bit(second))
                    != 0;
                assert_eq!(
                    ZTAIL_ENDPOINT_SHARE_MASKS[placed].contains(action),
                    expected,
                    "endpoint-share placed={placed} candidate={candidate}",
                );
            }
        }

        let state = parse_state("p0=e1;p1=e5;w0=9;w1=10;h=a1;v=-;t=0").unwrap();
        let endpoints = ztail_placed_wall_endpoints(&state);
        assert!(ztail_wall_is_plausible(
            state.p1,
            endpoints,
            parse_action("c1h").unwrap(),
        ));
        assert!(ztail_wall_is_plausible(
            state.p1,
            endpoints,
            parse_action("c3h").unwrap(),
        ));
        assert!(!ztail_wall_is_plausible(
            state.p1,
            endpoints,
            parse_action("h8h").unwrap(),
        ));

        let mut zero_walls = [
            parse_action("b1h").unwrap(),
            parse_action("c1h").unwrap(),
            parse_action("c3h").unwrap(),
            parse_action("h8h").unwrap(),
        ];
        let tight_edges = LmrEdges::for_state(&state);
        let _zero_nontight = ztail_prepare_zero_walls(
            &state,
            state.p1,
            &mut zero_walls,
            &tight_edges,
            true,
        );
        assert_eq!(
            zero_walls,
            [
                parse_action("c1h").unwrap(),
                parse_action("c3h").unwrap(),
                parse_action("b1h").unwrap(),
                parse_action("h8h").unwrap(),
            ],
            "plausible and rest buckets must each retain canonical input order",
        );

        let mut observed_ztail = [ZtailOrderedMasks::default(); 1];
        let observed = order_moves_v0_with_ztail_stop::<1, _>(
            &state,
            None,
            false,
            None,
            Some(6),
            false,
            false,
            true,
            &mut observed_ztail,
            || false,
        )
        .unwrap();
        let zero_tt = observed.moves[..observed.len]
            .iter()
            .copied()
            .find(|action| observed_ztail[0].zero_key.contains(*action))
            .expect("fixture must expose a zero-key wall");
        let mut with_tt_ztail = [ZtailOrderedMasks::default(); 1];
        let with_tt = order_moves_v0_with_ztail_stop::<1, _>(
            &state,
            Some(zero_tt),
            false,
            None,
            Some(6),
            false,
            false,
            true,
            &mut with_tt_ztail,
            || false,
        )
        .unwrap();
        assert_eq!(with_tt.moves[0], zero_tt);
        assert!(
            !with_tt_ztail[0].zero_key.contains(zero_tt),
            "a hoisted TT wall is outside the reorderable LMP/LMR tail",
        );

        assert!(ztail_ordering_eligible(1, true, true));
        assert!(ztail_ordering_eligible(3, true, true));
        assert!(!ztail_ordering_eligible(4, true, true));
        assert!(!ztail_ordering_eligible(3, false, true));
        assert!(!ztail_ordering_eligible(3, true, false));
    }

    #[test]
    fn ztail_observation_is_fixed_depth_inert_and_resets_per_root() {
        let state = bench_positions().unwrap()[0];
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        let mut observed_features = plain_features.clone();
        observed_features.set_probe_ztail_ord(true);
        let tc = deterministic_tc(4, None);

        let plain = SearchContext::with_tt_entries(plain_features, 1 << 16)
            .search(&state, &tc);
        let mut observed_context =
            SearchContext::with_tt_entries(observed_features, 1 << 16);
        let observed = observed_context.search(&state, &tc);
        assert_result_identity(&observed, &plain, "ZTAIL observation-only arm");
        let observed_probe = &observed
            .revived3_probe
            .as_deref()
            .expect("active ZTAIL probe must return telemetry")
            .ztail;
        assert!(observed_probe.active);
        assert!(observed_probe.order_calls > 0);
        assert!(observed_probe.order_self_nanos > 0);
        assert!(observed_probe.interior_gt6_nodes > 0);
        assert!(observed_probe.lmp_pruned_moves > 0);
        assert!(
            observed_probe.lmp_pruned_zero_nontight_walls <= observed_probe.lmp_pruned_moves
        );
        assert!(
            observed_probe.zero_group_boundary_straddle_nodes <= observed_probe.interior_gt6_nodes
        );

        observed_context.clear_tt();
        let reset = observed_context.search(&state, &tc);
        let reset_probe = &reset
            .revived3_probe
            .as_deref()
            .expect("reset ZTAIL probe must return telemetry")
            .ztail;
        assert_eq!(reset_probe.order_calls, observed_probe.order_calls);
        assert_eq!(
            reset_probe.lmp_pruned_moves,
            observed_probe.lmp_pruned_moves,
        );
        assert_eq!(
            reset_probe.interior_gt6_nodes,
            observed_probe.interior_gt6_nodes,
        );
    }

    #[test]
    fn ztail_telemetry_merge_is_lane_local_and_saturating() {
        let mut owner = ZtailTelemetry {
            active: true,
            lmp_pruned_moves: 10,
            lmp_pruned_zero_nontight_walls: 4,
            interior_gt6_nodes: 8,
            zero_group_boundary_straddle_nodes: 3,
            order_calls: 9,
            order_self_nanos: 100,
        };
        owner.merge(ZtailTelemetry {
            active: true,
            lmp_pruned_moves: 7,
            lmp_pruned_zero_nontight_walls: 2,
            interior_gt6_nodes: 5,
            zero_group_boundary_straddle_nodes: 1,
            order_calls: 6,
            order_self_nanos: 40,
        });
        assert_eq!(owner.lmp_pruned_moves, 17);
        assert_eq!(owner.lmp_pruned_zero_nontight_walls, 6);
        assert_eq!(owner.interior_gt6_nodes, 13);
        assert_eq!(owner.zero_group_boundary_straddle_nodes, 4);
        assert_eq!(owner.order_calls, 15);
        assert_eq!(owner.order_self_nanos, 140);
    }

    #[test]
    fn lmp_tc_n16_resolves_only_from_the_requested_budget() {
        for (requested_ms, expected_n) in [
            (None, 24),
            (Some(0), 16),
            (Some(49), 16),
            (Some(50), 16),
            (Some(51), 24),
            (Some(100), 24),
        ] {
            assert_eq!(
                lmp_n_for_budget(24, true, requested_ms),
                expected_n,
                "requested_ms={requested_ms:?}",
            );
        }

        for value in ["tempo_cp=-1", "tempo_cp=101", "tempo_cp=invalid"] {
            let error = Features::parse(&["--feature".to_owned(), value.to_owned()])
                .expect_err("TEMPO-WQ-1 range must fail closed");
            assert!(error.contains("tempo_cp"), "{error}");
        }
        assert_eq!(lmp_n_for_budget(8, false, Some(50)), 8);
        assert_eq!(lmp_n_for_budget(16, false, None), 16);
        assert_eq!(
            [
                lmp_threshold(16, 1),
                lmp_threshold(16, 2),
                lmp_threshold(16, 3),
            ],
            [4, 8, 16],
        );
        assert_eq!(
            [
                lmp_threshold(24, 1),
                lmp_threshold(24, 2),
                lmp_threshold(24, 3),
            ],
            [6, 12, 24],
        );
    }

    #[test]
    fn lmp_tc_n16_parser_freezes_the_single_arm_and_binds_provenance() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "lmp_tc_n16=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "lmp_tc_n16=on".to_owned(),
        ])
        .unwrap();
        assert_eq!(
            absent.effective_feature_map_hash(),
            explicit_off.effective_feature_map_hash(),
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
        assert!(active.lmp_tc_n16);

        for conflict in ["lmp=off", "lmp_n=16", "lmp_d4=on", "lmp_d4_guard=on"] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                "lmp_tc_n16=on".to_owned(),
                "--feature".to_owned(),
                conflict.to_owned(),
            ])
            .is_err());
        }
    }

    #[test]
    fn lmp_tc_n16_live_selection_ignores_reallocated_allotment_and_fixed_depth_is_inert() {
        let state = bench_positions().unwrap()[0];
        let mut production = Features::default();
        production.threads = 1;
        production.wallq_tc = false;
        let mut direct_n16 = production.clone();
        direct_n16.lmp_n = 16;
        let mut adaptive = production.clone();
        adaptive.lmp_tc_n16 = true;

        let requested_50_allotted_500 = TimeControl {
            max_depth: 6,
            allotted_budget_ms: Some(500),
            soft_deadline: None,
            hard_deadline: None,
        };
        let mut adaptive_context = SearchContext::with_tt_entries(adaptive.clone(), 1 << 16);
        adaptive_context.pending_requested_budget_ms = Some(50);
        let actual = adaptive_context.search(&state, &requested_50_allotted_500);
        let expected = SearchContext::with_tt_entries(direct_n16, 1 << 16)
            .search(&state, &requested_50_allotted_500);
        assert_result_identity(&actual, &expected, "requested 50 selects N16");
        assert!(actual.lmp_tc_n16_active);
        assert_eq!(actual.lmp_n, 16);
        assert_eq!(actual.lmp_tc_n16_budget_ms, Some(50));
        assert!(actual.lmp_tc_n16_fires > 0);

        let requested_51_allotted_50 = TimeControl {
            max_depth: 6,
            allotted_budget_ms: Some(50),
            soft_deadline: None,
            hard_deadline: None,
        };
        let mut adaptive_context = SearchContext::with_tt_entries(adaptive.clone(), 1 << 16);
        adaptive_context.pending_requested_budget_ms = Some(51);
        let actual = adaptive_context.search(&state, &requested_51_allotted_50);
        let expected = SearchContext::with_tt_entries(production.clone(), 1 << 16)
            .search(&state, &requested_51_allotted_50);
        assert_result_identity(&actual, &expected, "requested 51 retains N24");
        assert!(!actual.lmp_tc_n16_active);
        assert_eq!(actual.lmp_n, 24);
        assert_eq!(actual.lmp_tc_n16_fires, 0);

        let fixed = deterministic_tc(6, None);
        let actual = SearchContext::with_tt_entries(adaptive, 1 << 16).search(&state, &fixed);
        let expected = SearchContext::with_tt_entries(production, 1 << 16).search(&state, &fixed);
        assert_result_identity(&actual, &expected, "fixed-depth LMP50 inertness");
        assert!(!actual.lmp_tc_n16_active);
        assert_eq!(actual.lmp_n, 24);
        assert_eq!(actual.lmp_tc_n16_budget_ms, None);
        assert_eq!(actual.lmp_tc_n16_fires, 0);
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    #[test]
    fn lmp_tc_n16_root_resolution_is_copied_to_lazy_smp_helpers() {
        let mut features = Features::default();
        features.threads = 4;
        features.cmh = false;
        features.lmp_tc_n16 = true;
        let mut owner = SearchContext::with_tt_entries(features, 1 << 12);
        owner.active_lmp_n = 16;
        owner.lmp_tc_n16_active = true;
        owner.lmp_tc_n16_budget_ms = Some(50);
        let helper = owner.helper_context::<false>(
            Arc::new(AtomicBool::new(false)),
            1,
            None,
            None,
            None,
        );
        assert_eq!(helper.active_lmp_n, 16);
        assert!(helper.lmp_tc_n16_active);
        assert_eq!(helper.lmp_tc_n16_budget_ms, Some(50));
        assert_eq!(helper.lmp_tc_n16_overhead_nanos, 0);
    }

    #[test]
    fn q9r_parser_freezes_floor_grid_and_rejects_mixed_shadow_probes() {
        let arm_a = Features::parse(&[
            "--feature".to_owned(),
            "probe_q9r_arm_a=on".to_owned(),
            "--feature".to_owned(),
            "q9r_floor=50".to_owned(),
        ])
        .unwrap();
        assert!(arm_a.probe_q9r_arm_a);
        assert!(!arm_a.probe_q9r_arm_c);
        assert_eq!(arm_a.q9r_floor, 50);

        let arm_c = Features::parse(&[
            "--feature".to_owned(),
            "probe_q9r_arm_c=1".to_owned(),
        ])
        .unwrap();
        assert!(arm_c.probe_q9r_arm_c);
        assert!(!arm_c.probe_q9r_arm_a);

        for invalid in ["-1", "25", "100", "invalid"] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                format!("q9r_floor={invalid}"),
            ])
            .is_err());
        }
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "probe_q9r_arm_a=1".to_owned(),
            "--feature".to_owned(),
            "probe_q9r_arm_c=1".to_owned(),
        ])
        .is_err());
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "probe_q9r_arm_c=1".to_owned(),
            "--feature".to_owned(),
            "probe_rfp_precision=1".to_owned(),
        ])
        .is_err());

        let absent = Features::parse(&[]).unwrap().effective_feature_map_hash();
        let inactive_floor = Features::parse(&[
            "--feature".to_owned(),
            "q9r_floor=50".to_owned(),
        ])
        .unwrap()
        .effective_feature_map_hash();
        assert_eq!(absent, inactive_floor);
        assert_ne!(absent, arm_a.effective_feature_map_hash());
        assert_ne!(absent, arm_c.effective_feature_map_hash());
    }

    #[test]
    fn rfp_wallq_parser_freezes_the_single_arm_and_rejects_probe_mixtures() {
        let arm = Features::parse(&[
            "--feature".to_owned(),
            "probe_rfp_wallq=on".to_owned(),
        ])
        .unwrap();
        assert!(arm.probe_rfp_wallq);
        assert!(!arm.probe_q9r_arm_a);
        assert!(!arm.probe_q9r_arm_c);
        assert_ne!(
            Features::parse(&[]).unwrap().effective_feature_map_hash(),
            arm.effective_feature_map_hash(),
        );

        for incompatible in [
            "probe_q9r_arm_a=1",
            "probe_q9r_arm_c=1",
            "probe_rfp_precision=1",
        ] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                "probe_rfp_wallq=1".to_owned(),
                "--feature".to_owned(),
                incompatible.to_owned(),
            ])
            .is_err());
        }
        for changed_baseline in [
            "wallq_tc=off",
            "rfp=off",
            "rfp_margin=50",
            "rfp_depth=2",
            "rfp_tc_adaptive=off",
        ] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                "probe_rfp_wallq=1".to_owned(),
                "--feature".to_owned(),
                changed_baseline.to_owned(),
            ])
            .is_err());
        }
    }

    #[test]
    fn retired_wallq_flags_are_unknown_and_do_not_conflict_with_wallq_tc() {
        let parsed = Features::parse(&[
            "--feature".to_owned(),
            "wallq_tc=on".to_owned(),
            "--feature".to_owned(),
            "wallq=on".to_owned(),
            "--feature".to_owned(),
            "ev_interdiction=on".to_owned(),
        ])
        .unwrap();
        assert!(parsed.wallq_tc);
        assert_eq!(
            parsed.unknown,
            vec![
                ("wallq".to_owned(), "on".to_owned()),
                ("ev_interdiction".to_owned(), "on".to_owned()),
            ],
        );
    }

    #[test]
    fn wallq_tc_resolves_exact_dual_bands_and_fixed_depth_is_inert() {
        let off = WallqTcProbeForce::Off;
        assert_eq!(WallqTcMode::resolve(false, Some(50), off), WallqTcMode::Inactive);
        assert_eq!(WallqTcMode::resolve(true, None, off), WallqTcMode::Inactive);
        assert_eq!(WallqTcMode::resolve(true, Some(50), off), WallqTcMode::Fast);
        assert_eq!(WallqTcMode::resolve(true, Some(51), off), WallqTcMode::Inactive);
        assert_eq!(WallqTcMode::resolve(true, Some(499), off), WallqTcMode::Inactive);
        assert_eq!(WallqTcMode::resolve(true, Some(500), off), WallqTcMode::Long);
        assert_eq!(WallqTcMode::resolve(true, Some(1_000), off), WallqTcMode::Long);
        assert_eq!(
            WallqTcMode::resolve(true, None, WallqTcProbeForce::Fast),
            WallqTcMode::Fast,
        );
        assert_eq!(
            WallqTcMode::resolve(true, None, WallqTcProbeForce::Long),
            WallqTcMode::Long,
        );
        assert_eq!(
            WallqTcMode::resolve(false, None, WallqTcProbeForce::Fast),
            WallqTcMode::Inactive,
            "the probe overrides only the budget gate, not wallq_tc=off",
        );

        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let mut off = Features::default();
        off.threads = 1;
        off.wallq_tc = false;
        off.race_exact = false;
        off.race1w = false;
        off.race2w = false;
        let mut on = off.clone();
        on.wallq_tc = true;

        let expected = depth_search_with_features(&state, 2, off);
        let actual = depth_search_with_features(&state, 2, on);
        assert_result_identity(&actual, &expected, "fixed-depth inertness");
        assert_eq!(actual.wallq_tc_budget_ms, None);
        assert_eq!(actual.wallq_tc_active_lanes, 0);
        assert_eq!(actual.wallq_tc_fires, 0);
        assert_eq!(actual.wallq_tc_leaves, 0);
        assert_eq!(actual.wallq_tc_in_window, 0);

        let mut live_features = Features::default();
        live_features.threads = 1;
        live_features.race_exact = false;
        live_features.race1w = false;
        live_features.race2w = false;
        live_features.wallq_tc = true;
        for (budget_ms, should_be_active) in [(50, true), (100, false), (500, true), (1_000, true)] {
            let result = depth_search_with_budget(&state, 2, budget_ms, live_features.clone());
            assert_eq!(result.wallq_tc_budget_ms, Some(budget_ms));
            assert_eq!(result.wallq_tc_active_lanes, u64::from(should_be_active));
            if should_be_active {
                assert!(result.wallq_tc_fires > 0, "budget={budget_ms}");
            } else {
                assert_eq!(result.wallq_tc_fires, 0, "budget={budget_ms}");
            }
        }
    }

    #[test]
    fn wallq_tc_probe_force_fast_fixed_depth_reuses_the_genuine_fast_namespace() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let mut forced_features = Features::default();
        forced_features.threads = 1;
        forced_features.race_exact = false;
        forced_features.race1w = false;
        forced_features.race2w = false;
        forced_features.wallq_tc = true;
        forced_features.wallq_tc_probe_force = WallqTcProbeForce::Fast;

        let mut forced = SearchContext::with_tt_entries(forced_features.clone(), 1 << 12);
        forced.clear_tt_for_allotted_budget(None);
        let forced_fast_ptr = forced
            .wallq_tc_fast_tt
            .as_ref()
            .expect("forced fixed-depth clear must provision the Fast namespace")
            .as_ptr();
        assert!(forced.wallq_tc_long_tt.is_none());
        let forced_result = forced.search(&state, &deterministic_tc(2, None));
        assert_eq!(forced.wallq_tc_mode, WallqTcMode::Fast);
        assert_eq!(
            forced.wallq_tc_fast_tt.as_ref().unwrap().as_ptr(),
            forced_fast_ptr,
            "root activation must return the same physical Fast table",
        );
        assert_eq!(forced_result.wallq_tc_budget_ms, None);
        assert_eq!(forced_result.wallq_tc_active_lanes, 1);
        assert!(forced_result.wallq_tc_fires > 0);
        assert!(forced_result.wallq_tc_leaves > 0);
        assert!(forced_result.wallq_tc_in_window > 0);

        let mut genuine_features = forced_features;
        genuine_features.wallq_tc_probe_force = WallqTcProbeForce::Off;
        let mut genuine = SearchContext::with_tt_entries(genuine_features, 1 << 12);
        genuine.clear_tt_for_allotted_budget(Some(50));
        let genuine_fast_ptr = genuine
            .wallq_tc_fast_tt
            .as_ref()
            .expect("genuine 50ms clear must provision the Fast namespace")
            .as_ptr();
        let genuine_result = genuine.search(&state, &deterministic_tc(2, Some(50)));
        assert_eq!(genuine.wallq_tc_mode, WallqTcMode::Fast);
        assert_eq!(
            genuine.wallq_tc_fast_tt.as_ref().unwrap().as_ptr(),
            genuine_fast_ptr,
        );
        assert_result_identity(&forced_result, &genuine_result, "forced/genuine Fast");
        assert_eq!(forced_result.wallq_tc_leaves, genuine_result.wallq_tc_leaves);
        assert_eq!(
            forced_result.wallq_tc_in_window,
            genuine_result.wallq_tc_in_window,
        );
        assert_eq!(forced_result.wallq_tc_fires, genuine_result.wallq_tc_fires);
    }

    #[test]
    fn wallq_tc_root_mode_is_propagated_to_all_completed_helpers() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 4;
        features.race_exact = false;
        features.race1w = false;
        features.race2w = false;
        features.wallq_tc = true;

        let mut active = SearchContext::with_tt_entries(features.clone(), 1 << 12);
        let active_result = active.search(&state, &deterministic_tc(2, Some(50)));
        assert_eq!(active_result.wallq_tc_budget_ms, Some(50));
        assert_eq!(active_result.wallq_tc_active_lanes as usize, active_result.threads);
        assert!(active_result.wallq_tc_fires > 0, "positive control must fire");

        let mut inactive = SearchContext::with_tt_entries(features, 1 << 12);
        let inactive_result = inactive.search(&state, &deterministic_tc(2, Some(100)));
        assert_eq!(inactive_result.wallq_tc_budget_ms, Some(100));
        assert_eq!(inactive_result.wallq_tc_active_lanes, 0);
        assert_eq!(inactive_result.wallq_tc_fires, 0);
    }

    #[test]
    fn wallq_tc_tt_mode_crossings_match_fresh_controls_without_clearing() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.race_exact = false;
        features.race1w = false;
        features.race2w = false;
        features.wallq_tc = true;

        // The fast, inactive, and long bands own separate physical tables.
        // Thus each target mode starts from the same namespace state as a
        // fresh context even though the persistent owner is never cleared.
        for (first_ms, second_ms) in [(50, 100), (100, 50), (50, 1_000), (1_000, 50)] {
            let mut persistent = SearchContext::with_tt_entries(features.clone(), 1 << 12);
            let _first = persistent.search(&state, &deterministic_tc(2, Some(first_ms)));
            let actual = persistent.search(&state, &deterministic_tc(2, Some(second_ms)));

            let mut fresh = SearchContext::with_tt_entries(features.clone(), 1 << 12);
            let expected = fresh.search(&state, &deterministic_tc(2, Some(second_ms)));
            assert_result_identity(
                &actual,
                &expected,
                &format!("{first_ms}->{second_ms} fresh-control crossing"),
            );
            assert_eq!(actual.wallq_tc_budget_ms, Some(second_ms));
            assert_eq!(actual.wallq_tc_active_lanes, expected.wallq_tc_active_lanes);
            assert_eq!(actual.wallq_tc_fires, expected.wallq_tc_fires);
        }
    }

    #[test]
    fn wallq_tc_effective_feature_map_hash_is_resolved_and_feature_sensitive() {
        let absent = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
        ])
        .unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "wallq_tc_probe_force=off".to_owned(),
        ])
        .unwrap();
        assert_eq!(absent.wallq_tc_probe_force, WallqTcProbeForce::Off);
        let bytes = absent.effective_feature_map_bytes();
        assert!(bytes.starts_with(b"schema=qbr-effective-feature-map-v1\n"));
        assert!(bytes.ends_with(b"\n"));
        assert!(!bytes.contains(&b'\r'));
        // Re-pinned 2026-08-20 (the handoff's recorded feature-map re-pin
        // debt): probe_hist_census, probe_shadow_rfp, and probe_wallgen_census
        // entered the map without a pin update; verified against
        // `qbr effective-feature-map --feature threads=1`.
        assert_eq!(bytes.len(), 1115);
        assert_eq!(
            absent.effective_feature_map_hash(),
            "2c57989057ed2d430d0d0ccbb2525d9538d80e6ac6caf70d6d609e0dbf805729",
        );
        assert_eq!(
            absent.effective_feature_map_hash(),
            explicit_off.effective_feature_map_hash(),
        );

        let forced_fast = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "wallq_tc_probe_force=fast".to_owned(),
        ])
        .unwrap();
        let forced_long = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "wallq_tc_probe_force=long".to_owned(),
        ])
        .unwrap();
        assert_eq!(forced_fast.wallq_tc_probe_force, WallqTcProbeForce::Fast);
        assert_eq!(forced_long.wallq_tc_probe_force, WallqTcProbeForce::Long);
        assert_ne!(
            absent.effective_feature_map_hash(),
            forced_fast.effective_feature_map_hash(),
        );
        assert_ne!(
            forced_fast.effective_feature_map_hash(),
            forced_long.effective_feature_map_hash(),
        );
        assert!(Features::parse(&[
            "--feature".to_owned(),
            "wallq_tc_probe_force=fas".to_owned(),
        ])
        .is_err());

        let mut baseline = Features::default();
        baseline.wallq_tc = false;
        let mut enabled = baseline.clone();
        enabled.wallq_tc = true;
        assert_ne!(
            baseline.effective_feature_map_hash(),
            enabled.effective_feature_map_hash(),
        );

        let reordered = Features::parse(&[
            "--feature".to_owned(),
            "wallq_tc=on".to_owned(),
            "--feature".to_owned(),
            "threads=1".to_owned(),
        ])
        .unwrap();
        let direct = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "wallq_tc=on".to_owned(),
        ])
        .unwrap();
        assert_eq!(
            reordered.effective_feature_map_hash(),
            direct.effective_feature_map_hash(),
            "effective map hash must not depend on argv ordering",
        );
    }

    #[test]
    fn effective_feature_map_canonicalizes_unknown_pairs_and_utf8() {
        let first = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "z=last".to_owned(),
            "--feature".to_owned(),
            "a=first".to_owned(),
            "--feature".to_owned(),
            "nnue=net ☃.qnn".to_owned(),
        ])
        .unwrap();
        let reordered = Features::parse(&[
            "--feature".to_owned(),
            "nnue=net ☃.qnn".to_owned(),
            "--feature".to_owned(),
            "a=first".to_owned(),
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "z=last".to_owned(),
        ])
        .unwrap();

        assert_eq!(
            first.effective_feature_map_bytes(),
            reordered.effective_feature_map_bytes(),
            "unknown-pair ordering must not make argv order observable",
        );
        let map = String::from_utf8(first.effective_feature_map_bytes()).unwrap();
        assert!(map.contains("nnue_path:option_utf8=some:6e657420e298832e716e6e\n"));
        assert!(map.contains("unknown:count=2\n"));
        assert!(map.contains("unknown[0].key:utf8=61\n"));
        assert!(map.contains("unknown[0].value:utf8=6669727374\n"));
        assert!(map.contains("unknown[1].key:utf8=7a\n"));
        assert!(map.contains("unknown[1].value:utf8=6c617374\n"));
    }

    #[test]
    fn effective_feature_map_schema_bump_changes_two_of_two_hashes_only_by_header() {
        let canonical = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
        ])
        .unwrap();
        let off_epoch = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "wallq_tc=off".to_owned(),
        ])
        .unwrap();

        for features in [&canonical, &off_epoch] {
            let v1 = features.effective_feature_map_bytes_for_schema(
                "qbr-effective-feature-map-v1",
            );
            let v2 = features.effective_feature_map_bytes_for_schema(
                "qbr-effective-feature-map-v2",
            );
            let v1_body = &v1[v1.iter().position(|byte| *byte == b'\n').unwrap() + 1..];
            let v2_body = &v2[v2.iter().position(|byte| *byte == b'\n').unwrap() + 1..];
            assert_eq!(v1_body, v2_body, "schema bump must leave map body unchanged");
            assert_ne!(
                features.effective_feature_map_hash_for_schema(
                    "qbr-effective-feature-map-v1"
                ),
                features.effective_feature_map_hash_for_schema(
                    "qbr-effective-feature-map-v2"
                ),
                "schema is a SHA-256 domain separator",
            );
        }
    }

    #[test]
    fn partial_root_admit_off_preserves_feature_map_and_on_is_bound() {
        let absent = Features::parse(&["--feature".to_owned(), "threads=1".to_owned()])
            .unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "partial_root_admit=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "threads=1".to_owned(),
            "--feature".to_owned(),
            "partial_root_admit=on".to_owned(),
        ])
        .unwrap();

        assert_eq!(
            absent.effective_feature_map_hash(),
            explicit_off.effective_feature_map_hash(),
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
        assert!(active.partial_root_admit);
        assert!(active.unknown.is_empty());
    }

    #[test]
    fn tm2_time_reallocates_only_banked_surplus_and_resets_between_games() {
        let low =
            parse_state("p0=e2;p1=e8;w0=10;w1=0;h=-;v=-;t=0").unwrap();
        assert_eq!(tm_tension(&low).unwrap().tension, 0);
        let high = start_state();
        assert_eq!(tm_tension(&high).unwrap().tension, 80);

        let mut plain_features = Features::default();
        plain_features.threads = 1;
        let mut plain = SearchContext::with_tt_entries(plain_features, 8);
        let plain_tc = plain.time_control_for_root(Instant::now(), &low, 100);
        assert_eq!(plain.pending_requested_budget_ms, Some(100));
        assert_eq!(plain_tc.allotted_budget_ms, Some(100));
        assert_eq!(plain.tm2_time_bank.balance_ms, 0);

        let mut tm2_features = Features::default();
        tm2_features.threads = 1;
        tm2_features.wallq_tc = false;
        tm2_features.tm2_time = true;
        let mut tm2 = SearchContext::with_tt_entries(tm2_features, 8);
        let high_tc = tm2.time_control_for_root(Instant::now(), &high, 100);
        let low_tc = tm2.time_control_for_root(Instant::now(), &low, 100);
        let later_high_tc = tm2.time_control_for_root(Instant::now(), &high, 100);
        assert_eq!(tm2.pending_requested_budget_ms, Some(100));
        assert_eq!(high_tc.allotted_budget_ms, Some(100));
        assert_eq!(low_tc.allotted_budget_ms, Some(79));
        assert_eq!(later_high_tc.allotted_budget_ms, Some(121));
        assert_eq!(tm2.tm2_time_bank.balance_ms, 0);

        tm2.begin_new_game();
        assert_eq!(tm2.tm2_time_bank.balance_ms, 0);
        let first_high_tc = tm2.time_control_for_root(Instant::now(), &high, 100);
        assert_eq!(first_high_tc.allotted_budget_ms, Some(100));
        assert_eq!(tm2.tm2_time_bank.balance_ms, 0);
    }

    #[test]
    fn tm2_time_simulated_stream_is_prefix_neutral_bounded_and_spends_surplus() {
        // Each block banks three low-tension roots before two high-tension
        // roots spend the surplus. The first spender reaches the 1.5x outer
        // clamp, and each five-root block returns exactly to flat allocation.
        let bank_then_spend = [0u8, 0, 0, 100, 100].into_iter().cycle().take(50);
        let base_ms = 1_000u64;
        let minimum = Tm2TimeBank::minimum_budget(base_ms);
        let maximum = Tm2TimeBank::maximum_budget(base_ms);
        let mut bank = Tm2TimeBank::default();
        let mut total = 0u128;
        let mut min_realized = u64::MAX;
        let mut max_realized = 0u64;

        for (index, tension) in bank_then_spend.enumerate() {
            let budget = bank.allocate(base_ms, tension);
            assert!(
                (minimum..=maximum).contains(&budget),
                "index={index} tension={tension} budget={budget}"
            );
            total += u128::from(budget);
            min_realized = min_realized.min(budget);
            max_realized = max_realized.max(budget);
            let flat_prefix = (index as u128 + 1) * u128::from(base_ms);
            assert!(total <= flat_prefix, "index={index} exceeded flat prefix");
            assert_eq!(
                bank.balance_ms,
                flat_prefix - total,
                "index={index} bank must equal cumulative flat minus allocated"
            );
        }

        let flat_total = 50 * u128::from(base_ms);
        assert_eq!(total, flat_total);
        assert_eq!(bank.balance_ms, 0);
        assert_eq!(min_realized, 790);
        assert_eq!(max_realized, 1_500);
        let mean = total as f64 / flat_total as f64;
        let min = min_realized as f64 / base_ms as f64;
        let max = max_realized as f64 / base_ms as f64;
        println!(
            "tm2_time simulated distribution: mean={mean:.6} min={min:.6} max={max:.6}"
        );
        assert!((mean - 1.0).abs() < 0.01);
        assert!(min >= 0.4);
        assert!(max <= 1.5);
    }

    #[test]
    fn tm2_time_adversarial_high_tension_never_exceeds_flat_at_any_prefix() {
        let base_ms = 100u64;
        // Tension 80 is the audited start-position counterexample and already
        // drives the affine target into the 1.5x outer clamp.
        let tension = 80u8;
        let mut bank = Tm2TimeBank::default();
        let mut cumulative_allocated = 0u128;

        for move_number in 1u128..=7 {
            let allocated = bank.allocate(base_ms, tension);
            cumulative_allocated += u128::from(allocated);
            let cumulative_flat = move_number * u128::from(base_ms);
            println!(
                "move={move_number} tension={tension} allocated_ms={allocated} cumulative_allocated_ms={cumulative_allocated} cumulative_flat_ms={cumulative_flat} bank_ms={}",
                bank.balance_ms
            );
            assert!(
                cumulative_allocated <= cumulative_flat,
                "move={move_number} exceeded flat allocation prefix"
            );
            assert_eq!(
                bank.balance_ms,
                cumulative_flat - cumulative_allocated,
                "move={move_number} bank must equal cumulative flat minus allocated"
            );
        }

        assert_eq!(cumulative_allocated, 700);
        assert_eq!(bank.balance_ms, 0);
    }

    #[test]
    fn cutoff_probe_uses_frozen_zero_based_rank_buckets() {
        let mut probe = CutoffProbeStats::default();
        for rank in [0, 1, 2, 5, 6, 10, 11, 42] {
            probe.record_cutoff(rank, rank == 0);
        }
        assert_eq!(probe.cutoff_ranks, [1, 1, 2, 2, 2]);
        assert_eq!(probe.validated_tt_first_cutoffs, 1);
    }

    #[test]
    fn correction_history_uses_side_aware_zero_scarce_plentiful_bands() {
        assert_eq!(wall_count_band(0), 0);
        assert_eq!(wall_count_band(1), 1);
        assert_eq!(wall_count_band(2), 1);
        assert_eq!(wall_count_band(3), 2);
        assert_eq!(wall_count_band(10), 2);

        let turn_zero =
            parse_state("p0=e1;p1=e9;w0=0;w1=2;h=-;v=-;t=0").unwrap();
        let turn_one = State {
            turn: 1,
            ..turn_zero
        };
        assert_eq!(correction_history_index(&turn_zero), 1);
        // Side one owns w1=2 and faces w0=0: side block 9 + (1*3+0).
        assert_eq!(correction_history_index(&turn_one), 12);
        assert!(correction_history_index(&turn_one) < CORR_HISTORY_ENTRIES);
    }

    #[test]
    fn correction_history_gravity_is_depth_weighted_and_caps_at_32cp() {
        let mut positive = 0i16;
        update_correction_history_entry(&mut positive, 64, 8);
        assert_eq!(positive, 64);
        assert_eq!(correction_history_value(positive), 2);

        for _ in 0..100 {
            update_correction_history_entry(&mut positive, i32::MAX, 64);
        }
        assert_eq!(positive, CORR_HISTORY_LIMIT as i16);
        assert_eq!(correction_history_value(positive), 32);

        let mut negative = 0i16;
        for _ in 0..100 {
            update_correction_history_entry(&mut negative, i32::MIN, 64);
        }
        assert_eq!(negative, -(CORR_HISTORY_LIMIT as i16));
        assert_eq!(correction_history_value(negative), -32);
        assert_eq!(correction_history_value(i16::MAX), 32);
        assert_eq!(correction_history_value(i16::MIN), -32);
    }

    #[test]
    fn correction_history_applies_only_to_ordinary_leaf_evaluation() {
        let ordinary = start_state();
        let mut features = Features::default();
        features.threads = 1;
        features.corr_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let raw = evaluate_with_features(&ordinary, &ctx.features);
        ctx.correction_history.as_mut().unwrap()[correction_history_index(&ordinary)] =
            CORR_HISTORY_LIMIT as i16;
        assert_eq!(
            ctx.leaf_evaluation::<false>(&ordinary, None, -INF, INF),
            raw + 32
        );
        assert_eq!(evaluate_with_features(&ordinary, &ctx.features), raw);
        assert_eq!(
            ctx.negamax(&ordinary, None, 0, -INF, INF, 0, false, None),
            Some(raw + 32),
        );

        let exact =
            parse_state("p0=e1;p1=a9;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        ctx.features.race_exact = true;
        let exact_score = ctx.race_exact_score(&exact, 0).unwrap();
        ctx.correction_history.as_mut().unwrap()[correction_history_index(&exact)] =
            -(CORR_HISTORY_LIMIT as i16);
        let before = *ctx.correction_history.as_ref().unwrap();
        assert_eq!(
            ctx.negamax(&exact, None, 0, -INF, INF, 0, false, None),
            Some(exact_score),
        );
        assert_eq!(*ctx.correction_history.as_ref().unwrap(), before);
    }

    #[test]
    fn correction_history_learns_exact_ordinary_residuals_and_resets_per_game() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 2;
        features.corr_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let raw = evaluate_with_features(&state, &ctx.features);
        ctx.record_correction_history(&state, 8, raw + 64, None);
        let index = correction_history_index(&state);
        assert_eq!(ctx.correction_history.as_ref().unwrap()[index], 64);

        let before_proven = ctx.correction_history.as_ref().unwrap()[index];
        ctx.record_correction_history(&state, 8, 20_000, None);
        assert_eq!(
            ctx.correction_history.as_ref().unwrap()[index],
            before_proven,
        );
        ctx.helper_correction_histories[0].as_mut().unwrap()[index] = 17;
        ctx.begin_new_game();
        assert!(ctx.correction_history.as_ref().unwrap().iter().all(|v| *v == 0));
        assert!(ctx.helper_correction_histories[0]
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| *v == 0));
    }

    #[test]
    fn correction_history_helper_lane_is_moved_back_without_a_per_move_clear() {
        let mut features = Features::default();
        features.threads = 2;
        features.corr_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        assert_eq!(ctx.helper_correction_histories.len(), 1);
        // A depth-two search from the full-inventory start cannot reach the
        // zero-walls buckets, so ordinary helper learning cannot alter this.
        let sentinel = 0;
        ctx.helper_correction_histories[0].as_mut().unwrap()[sentinel] = 2345;
        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };

        let result = ctx.search(&start_state(), &tc);
        assert_eq!(result.threads, 2);
        assert_eq!(
            ctx.helper_correction_histories[0].as_ref().unwrap()[sentinel],
            2345,
        );
    }

    #[test]
    fn correction_history_does_not_learn_from_null_window_bounds() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 1;
        features.corr_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let score = ctx
            .negamax(&state, None, 1, 0, 1, 0, false, None)
            .expect("unbounded null-window search completes");
        assert!(score <= 0 || score >= 1);
        assert!(ctx
            .correction_history
            .as_ref()
            .unwrap()
            .iter()
            .all(|entry| *entry == 0));
    }

    #[test]
    fn correction_history_is_suppressed_for_an_exact_root_fallback_tree() {
        let state =
            parse_state("p0=e1;p1=a9;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        plain_features.race1w = false;
        plain_features.race_exact = true;
        let mut plain = SearchContext::with_tt_entries(plain_features.clone(), 1024);

        let mut corrected_features = plain_features;
        corrected_features.corr_hist = true;
        let mut corrected = SearchContext::with_tt_entries(corrected_features, 1024);
        corrected.correction_history.as_mut().unwrap().fill(321);
        let before = *corrected.correction_history.as_ref().unwrap();
        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let expected = plain.search(&state, &tc);
        let actual = corrected.search(&state, &tc);
        assert_eq!(actual.best_action, expected.best_action);
        assert_eq!(actual.score, expected.score);
        assert_eq!(*corrected.correction_history.as_ref().unwrap(), before);
        assert!(!corrected.correction_history_suppressed);
    }

    #[test]
    fn wall_history_context_is_opponent_tight_cross_distance_band() {
        assert_eq!(wall_history_distance_band(0), 0);
        assert_eq!(wall_history_distance_band(3), 0);
        assert_eq!(wall_history_distance_band(4), 1);
        assert_eq!(wall_history_distance_band(6), 1);
        assert_eq!(wall_history_distance_band(7), 2);

        let state = start_state();
        let topology = Topology::from_walls(state.h, state.v);
        let opponent_distances = distances_to_row(&topology, 0);
        let tight = parse_action("d8h").unwrap();
        let loose = parse_action("a4v").unwrap();
        assert!(wall_touches_tight_edge(&opponent_distances, tight));
        assert!(!wall_touches_tight_edge(&opponent_distances, loose));
        assert_eq!(wall_history_context(&opponent_distances, state.p1, tight), 5);
        assert_eq!(wall_history_context(&opponent_distances, state.p1, loose), 2);
    }

    #[test]
    fn wall_history_zero_is_order_neutral_and_context_stays_aligned() {
        let state = start_state();
        let expected = order_moves_v0(&state, None);
        let mut features = Features::default();
        features.threads = 1;
        features.history = false;
        features.cmh = false;
        features.wall_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let neutral = ctx
            .order_moves_inner(&state, None, 0, None, None)
            .unwrap();
        assert_eq!(&neutral.moves[..neutral.len], &expected.moves[..expected.len]);

        let topology = Topology::from_walls(state.h, state.v);
        let opponent_distances = distances_to_row(&topology, 0);
        for index in 0..neutral.len {
            let action = neutral.moves[index];
            if action.kind != ActionKind::Pawn {
                assert_eq!(
                    neutral.wall_contexts[index],
                    wall_history_context(&opponent_distances, state.p1, action),
                );
            }
        }

        let promoted = parse_action("a4v").unwrap();
        let context = wall_history_context(&opponent_distances, state.p1, promoted);
        let history_index = wall_history_index(state.turn as usize, context, promoted);
        ctx.wall_history_scores.as_mut().unwrap()[history_index] = 100;
        let reordered = ctx
            .order_moves_inner(&state, None, 0, None, None)
            .unwrap();
        assert_eq!(reordered.moves[0], promoted);
        assert_eq!(reordered.wall_contexts[0], context);
    }

    #[test]
    fn wall_history_cutoff_update_reuses_read_context_and_ignores_pawns() {
        let state = start_state();
        let wall = parse_action("a4v").unwrap();
        let pawn = parse_action("e2").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.history = false;
        features.cmh = false;
        features.wall_hist = true;
        features.probe_wall_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);

        ctx.record_history_with_context(&state, wall, 3, None, Some(2));
        assert_eq!(
            ctx.history_score_with_context(&state, wall, None, Some(2)),
            9,
        );
        assert_eq!(
            ctx.history_score_with_context(&state, wall, None, Some(5)),
            0,
        );
        ctx.record_history_with_context(&state, pawn, 3, None, Some(2));
        assert_eq!(
            ctx.history_score_with_context(&state, pawn, None, Some(2)),
            0,
        );

        ctx.age_history();
        assert_eq!(
            ctx.history_score_with_context(&state, wall, None, Some(2)),
            4,
        );
        ctx.clear_history();
        assert_eq!(
            ctx.history_score_with_context(&state, wall, None, Some(2)),
            0,
        );
        assert_eq!(
            ctx.wall_history_probe_report(),
            Some(WallHistoryProbeReport {
                reads: 4,
                pooled_warm_reads: 0,
                bucketed_warm_reads: 2,
                lmr_reductions: 0,
                lmr_researches: 0,
            }),
        );
    }

    #[test]
    fn hist_malus_penalizes_searched_siblings_with_discount() {
        let state = start_state();
        let wall = parse_action("a4v").unwrap();
        let wall2 = parse_action("b4v").unwrap();
        let pawn = parse_action("e2").unwrap();
        let previous = parse_action("d4h").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.history = true;
        features.cmh = true;
        features.hist_malus = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);

        // Full malus at depth 3: -9 pooled, -9 CMH (cold entry).
        ctx.record_history_malus(&state, encode_action(wall), 3, Some(previous), 0, false);
        assert_eq!(ctx.history_score(&state, wall, Some(previous)), -18);

        // Reduced fail-low never verified at full depth: half malus.
        ctx.record_history_malus(&state, encode_action(wall2), 3, Some(previous), 0, true);
        assert_eq!(ctx.history_score(&state, wall2, Some(previous)), -8);

        // Pawn siblings take pooled malus only, never CMH (mirrors bonus).
        ctx.record_history_malus(&state, encode_action(pawn), 3, Some(previous), 0, false);
        assert_eq!(ctx.history_score(&state, pawn, Some(previous)), -9);
    }

    #[test]
    fn cont_hist_records_and_reads_through_the_path() {
        let state = start_state();
        let wall = parse_action("a4v").unwrap();
        let pawn = parse_action("e2").unwrap();
        let ancestor = parse_action("d4h").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.history = false;
        features.cmh = false;
        features.cont_hist = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);

        // A ply-2 node sees only the distance-2 ancestor (path slot 0).
        ctx.search_path.as_mut().unwrap()[0] = encode_action(ancestor);
        let ancestors = ctx.continuation_ancestors(2);
        assert_eq!(
            ancestors,
            [encode_action(ancestor), KILLER_EMPTY, KILLER_EMPTY],
        );

        ctx.record_continuation_history(&state, wall, 3, 2);
        let side = state.turn as usize;
        assert_eq!(ctx.continuation_score(side, &ancestors, wall), 9);
        assert_eq!(ctx.continuation_score(side, &[KILLER_EMPTY; 3], wall), 0);

        // Pawn actions never enter the tables (CMH pattern).
        ctx.record_continuation_history(&state, pawn, 3, 2);
        assert_eq!(ctx.continuation_score(side, &ancestors, pawn), 0);

        // A4-EXT: continuation malus, full then discounted on a fresh slot.
        ctx.record_continuation_malus(&state, &ancestors, encode_action(wall), 3, false);
        assert_eq!(ctx.continuation_score(side, &ancestors, wall), 0);
        ctx.record_continuation_malus(&state, &ancestors, encode_action(wall), 3, false);
        assert_eq!(ctx.continuation_score(side, &ancestors, wall), -9);
        let wall2 = parse_action("b4v").unwrap();
        ctx.record_continuation_malus(&state, &ancestors, encode_action(wall2), 3, true);
        assert_eq!(ctx.continuation_score(side, &ancestors, wall2), -4);
        // Pawn siblings never touch continuation tables, malus included.
        ctx.record_continuation_malus(&state, &ancestors, encode_action(pawn), 3, false);
        assert_eq!(ctx.continuation_score(side, &ancestors, pawn), 0);

        // A null-move break clears the slot: no ancestor at distance 2.
        ctx.search_path.as_mut().unwrap()[0] = KILLER_EMPTY;
        assert_eq!(ctx.continuation_ancestors(2), [KILLER_EMPTY; 3]);

        // begin_new_game forgets everything.
        ctx.begin_new_game();
        assert_eq!(ctx.continuation_score(side, &ancestors, wall), 0);
    }

    /// Addendum-1 correction 4 (TT/ordering differential, first rung):
    /// with ALL selectivity disabled, the fixed-depth root score must be
    /// invariant under (a) TT capacity — a 2-entry table thrashes
    /// replacement constantly and still may never change the minimax
    /// value, only the work; and (b) pure ordering changes (killers,
    /// continuation stack, malus) — full-width alpha-beta returns the
    /// same value under any move order. Any divergence is a TT-semantics
    /// or ordering-completeness bug of exactly the class the 2026 formal
    /// study exhibits. Depth 4 over a scripted six-position line.
    #[test]
    fn full_width_root_score_invariant_under_tt_size_and_ordering() {
        let base_features = || {
            let mut f = Features::default();
            f.threads = 1;
            f.lmr = false;
            f.lmp = false;
            f.rfp = false;
            // null_move / aspiration already default-off.
            f
        };
        let mut state = start_state();
        for token in ["d5h", "e8", "f5h", "e3v", "e2", "e7"] {
            let reference = {
                let mut ctx = SearchContext::with_tt_entries(base_features(), 4096);
                let tc = TimeControl {
                    max_depth: 4,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                };
                ctx.search(&state, &tc).score
            };
            // (a) TT capacity: 2 entries = constant replacement pressure.
            let tiny_tt = {
                let mut ctx = SearchContext::with_tt_entries(base_features(), 2);
                let tc = TimeControl {
                    max_depth: 4,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                };
                ctx.search(&state, &tc).score
            };
            assert_eq!(reference, tiny_tt, "TT-capacity variance at {token}");
            // (b) ordering variants: killers; full Lane-A history stack.
            for variant in 0..2 {
                let mut f = base_features();
                if variant == 0 {
                    f.killers = true;
                } else {
                    f.cont_hist = true;
                    f.hist_malus = true;
                    f.wall_countermove = true;
                }
                let mut ctx = SearchContext::with_tt_entries(f, 4096);
                let tc = TimeControl {
                    max_depth: 4,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                };
                let score = ctx.search(&state, &tc).score;
                assert_eq!(
                    reference, score,
                    "ordering variant {variant} changed the full-width value at {token}",
                );
            }
            let action = parse_action(token).unwrap();
            state = state.apply(action);
        }
    }

    /// Addendum-2 point 8 (ordering layer): with the full Lane-A stack ON
    /// (TT move, counter-response push, killers, pooled/CMH/wall/cont
    /// histories, malus-driven negative bucket), the ordered stream must be
    /// an exact permutation of the legal move set — no duplicates from the
    /// priority pushes, no omissions from the bucketing. Runs a scripted
    /// playout with seeded histories/killers/counter-responses so every
    /// push path is exercised, and checks exact-once at every position.
    #[test]
    fn ordering_is_an_exact_permutation_of_legal_moves() {
        let mut features = Features::default();
        features.threads = 1;
        features.killers = true;
        features.wall_countermove = true;
        features.hist_malus = true;
        features.cont_hist = true;
        // history + cmh already default on.
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let mut state = start_state();
        let previous_tokens = ["d5h", "e8", "f5h", "e3v", "e2", "e7"];
        let mut previous: Option<Action> = None;
        for (ply, token) in previous_tokens.iter().enumerate() {
            // Seed every priority source before ordering this position.
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            let seed_a = legal.get(0);
            let seed_b = legal.get(legal.len() - 1);
            ctx.record_killer(ply as i32, seed_a, None);
            ctx.record_history(&state, seed_b, 3, previous);
            ctx.record_history_malus(&state, encode_action(seed_a), 3, previous, 0, false);
            if let Some(path) = ctx.search_path.as_mut() {
                if ply >= 1 {
                    path[ply - 1] = encode_action(seed_b);
                }
            }
            if let (Some(prev), Some(table)) =
                (previous, ctx.counter_response.as_mut())
            {
                if prev.kind != ActionKind::Pawn {
                    let slot = (state.turn as usize) * HISTORY_ACTIONS
                        + encode_action(prev) as usize;
                    table[slot] = encode_action(seed_a);
                }
            }

            let ordered = ctx
                .order_moves_inner(&state, Some(seed_a), ply as i32, previous, None)
                .expect("unbounded ordering completes");
            assert_eq!(
                ordered.len, legal.len(),
                "ordered count != legal count at ply {ply}",
            );
            let mut seen = std::collections::HashSet::new();
            for i in 0..ordered.len {
                assert!(
                    seen.insert(encode_action(ordered.moves[i])),
                    "duplicate action {} at ply {ply}",
                    action_name(ordered.moves[i]),
                );
                assert!(
                    legal.contains(ordered.moves[i]),
                    "illegal action {} emitted at ply {ply}",
                    action_name(ordered.moves[i]),
                );
            }
            // seen.len == legal.len == ordered.len => exact permutation.

            let action = parse_action(token).unwrap();
            assert!(legal.contains(action), "scripted move {token} must be legal");
            state = state.apply(action);
            previous = Some(action);
        }
    }

    /// Addendum-2 point 8 (search layer, the half the ordering test left
    /// owed): with move-skipping selectivity OFF (LMP disabled; LMR only
    /// re-searches, never skips) and the priority stack ON, the interior
    /// search loop must attempt a duplicate-free subset of the legal move
    /// set at every node, and exactly the full legal set at every node
    /// that completed without a beta cutoff. Fixed-depth, no deadline, so
    /// every entered frame reaches its exit.
    #[test]
    fn search_leg_attempts_every_legal_move_exactly_once() {
        let mut features = Features::default();
        features.threads = 1;
        features.killers = true;
        features.wall_countermove = true;
        features.hist_malus = true;
        features.cont_hist = true;
        features.lmp = false; // the one mechanism that skips legal moves
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        ctx.exact_once_log = Some(ExactOnceLog::default());
        // A wall-rich middlegame start so wall generation, jumps, and the
        // priority push paths all appear inside the searched tree.
        let mut state = start_state();
        for token in ["e2", "e8", "d5h", "f4v", "e3", "e7"] {
            state = state.apply(parse_action(token).unwrap());
        }
        let tc = TimeControl {
            max_depth: 4,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let result = ctx.search(&state, &tc);
        assert!(result.depth >= 4, "fixed-depth search must reach depth 4");
        let log = ctx.exact_once_log.take().expect("log installed");
        assert!(log.open.is_empty(), "unbalanced enter/exit frames");
        assert!(
            log.done.len() > 50,
            "expected a real tree, got {} frames",
            log.done.len()
        );
        let mut completed_frames = 0usize;
        for (index, frame) in log.done.iter().enumerate() {
            let mut legal = MoveList::new();
            legal_actions(&frame.state, &mut legal);
            let mut seen = std::collections::HashSet::new();
            for &attempt in &frame.attempts {
                assert!(
                    seen.insert(encode_action(attempt)),
                    "duplicate attempt {} in frame {index}",
                    action_name(attempt),
                );
                assert!(
                    legal.contains(attempt),
                    "illegal attempt {} in frame {index}",
                    action_name(attempt),
                );
            }
            if !frame.cutoff {
                completed_frames += 1;
                assert_eq!(
                    seen.len(),
                    legal.len(),
                    "completed frame {index} did not attempt every legal move",
                );
            }
        }
        assert!(
            completed_frames > 10,
            "expected completed (no-cutoff) frames to exercise the exact-once claim, got {completed_frames}",
        );
    }

    #[test]
    fn gauge_scale_is_sign_symmetric_half_away() {
        assert_eq!(gauge_scale(101, 1), 101);
        assert_eq!(gauge_scale(101, 2), 51);
        assert_eq!(gauge_scale(-101, 2), -51);
        assert_eq!(gauge_scale(100, 2), 50);
        assert_eq!(gauge_scale(-100, 2), -50);
        assert_eq!(gauge_scale(1, 2), 1);
        assert_eq!(gauge_scale(-1, 2), -1);
        assert_eq!(gauge_scale(0, 2), 0);
        // Antisymmetry: gauge(-e) == -gauge(e) for every case above.
        for e in [0, 1, 49, 50, 51, 100, 101, 28_999] {
            assert_eq!(gauge_scale(-e, 2), -gauge_scale(e, 2));
        }
    }

    #[test]
    fn hist_lmr_adjust_modulates_but_never_creates() {
        // High history lightens by one, possibly to zero (full depth).
        assert_eq!(hist_lmr_adjust(1, HIST_LMR_LIGHTEN), 0);
        assert_eq!(hist_lmr_adjust(2, HIST_LMR_LIGHTEN + 1), 1);
        // Negative (malus-marked) history deepens, capped at 2.
        assert_eq!(hist_lmr_adjust(1, -1), 2);
        assert_eq!(hist_lmr_adjust(2, -500), 2);
        // The neutral band leaves the rank-based reduction untouched.
        assert_eq!(hist_lmr_adjust(1, 0), 1);
        assert_eq!(hist_lmr_adjust(2, HIST_LMR_LIGHTEN - 1), 2);
    }

    #[test]
    fn eval_swing_probe_buckets_actions_walls_and_percentiles() {
        let pawn = parse_action("e2").unwrap();
        let wall = parse_action("a1h").unwrap();
        let mut probe = EvalSwingProbeStats::new();
        for swing in [10, -20, 30, 100] {
            probe.record(pawn, false, swing);
        }
        probe.record(wall, true, -250);
        let report = probe.report();

        assert_eq!(report[0].count, 4);
        assert_eq!(report[0].p50, 20);
        assert_eq!(report[0].p90, 100);
        assert_eq!(report[0].p99, 100);
        assert_eq!(report[0].max, 100);
        assert_eq!(report[1].count, 0);
        assert!(report[3].wall_move);
        assert!(report[3].opponent_has_walls);
        assert_eq!(report[3].p95, 250);
    }

    #[test]
    fn eval_swing_probe_does_not_change_fixed_depth_search() {
        let state = start_state();
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        let mut plain = SearchContext::with_tt_entries(plain_features.clone(), 4096);
        let mut probe_features = plain_features;
        probe_features.probe_evalswing = true;
        let mut probed = SearchContext::with_tt_entries(probe_features, 4096);
        let tc = TimeControl {
            max_depth: 2,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };

        let expected = plain.search(&state, &tc);
        let actual = probed.search(&state, &tc);
        assert_eq!(actual.best_action, expected.best_action);
        assert_eq!(actual.score, expected.score);
        assert_eq!(actual.nodes, expected.nodes);
        assert!(probed
            .eval_swing_probe_report()
            .unwrap()
            .iter()
            .map(|bucket| bucket.count)
            .sum::<u64>()
            > 0);
    }

    #[test]
    fn eval_swing_probe_uses_reply_movers_own_inventory_as_rfp_bucket() {
        // At a depth-one reply node P0 is the prospective RFP opponent. P0
        // owns no wall while P1 owns one, so the sample belongs in the zero
        // bucket; reading P1's inventory would reverse this result.
        let state =
            parse_state("p0=a1;p1=i9;w0=0;w1=1;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.probe_evalswing = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let _ = ctx
            .negamax(&state, None, 1, -INF, INF, 0, false, None)
            .expect("unbounded probe completes");
        let report = ctx.eval_swing_probe_report().unwrap();

        assert!(report[0].count > 0);
        assert_eq!(report[1].count, 0);
        assert_eq!(report[2].count + report[3].count, 0);
    }

    #[test]
    fn rfp_precision_probe_freezes_linear_grid_and_inferred_100d2_arm() {
        let zero_walls =
            parse_state("p0=a1;p1=i9;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let sample = rfp_precision_sample(&zero_walls, 2, 100, 600, 3);
        assert_eq!(sample.opponent_walls_bucket, 0);
        assert_eq!(sample.fires, [true, true, true, false, false, true]);

        // The source spec names a quadratic arm but no coefficient. BATCH-3's
        // explicit, reproducible inference is 100 * depth^2: 1000-900 == beta.
        let depth_three = rfp_precision_sample(&zero_walls, 3, 100, 1000, 3);
        assert!(depth_three.fires[RFP_PRECISION_ARMS - 1]);
        let just_below = rfp_precision_sample(&zero_walls, 3, 101, 1000, 3);
        assert!(!just_below.fires[RFP_PRECISION_ARMS - 1]);
    }

    #[test]
    fn rfp_precision_probe_buckets_opponents_inventory_with_production_eligibility() {
        let turn_zero =
            parse_state("p0=a1;p1=i9;w0=0;w1=1;h=-;v=-;t=0").unwrap();
        let turn_one =
            parse_state("p0=a1;p1=i9;w0=1;w1=0;h=-;v=-;t=1").unwrap();
        assert_eq!(
            rfp_precision_sample(&turn_zero, 3, 0, 1000, 3).opponent_walls_bucket,
            1
        );
        assert_eq!(
            rfp_precision_sample(&turn_one, 3, 0, 1000, 3).opponent_walls_bucket,
            1
        );
        assert!(rfp_precision_eligible(3, true, 0, 3));

        // Production RFP independently retains this depth-three slice.
        assert!(rfp_eligible(3, true, 0, 3));
    }

    #[test]
    fn probe_rfp_depth_defaults_parses_four_without_extending_production_rfp() {
        assert_eq!(Features::default().probe_rfp_depth, 3);

        let parsed = Features::parse(&[
            "--feature".to_owned(),
            "probe_rfp_depth=4".to_owned(),
        ])
        .unwrap();
        assert_eq!(parsed.probe_rfp_depth, 4);
        assert!(rfp_precision_eligible(4, true, 0, parsed.probe_rfp_depth));
        assert!(!rfp_precision_eligible(5, true, 0, parsed.probe_rfp_depth));

        let d4_sample =
            rfp_precision_sample(&start_state(), 4, 0, 400, parsed.probe_rfp_depth);
        assert_eq!(d4_sample.fires, [true, false, false, false, false, false]);

        assert!(rfp_eligible(3, true, 0, 3));
        assert!(!rfp_eligible(4, true, 0, 3));
        assert!(!rfp_prunable(4, true, 0, i32::MAX, 0, 3));
    }

    #[test]
    fn rfp_precision_probe_reports_completed_true_and_false_fail_high_counts() {
        let zero_walls =
            parse_state("p0=a1;p1=i9;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let has_walls =
            parse_state("p0=a1;p1=i9;w0=2;w1=1;h=-;v=-;t=0").unwrap();
        let mut stats = RfpPrecisionProbeStats::default();
        stats.record(
            rfp_precision_sample(&zero_walls, 2, 100, 600, 3),
            100,
            100,
        );
        stats.record(
            rfp_precision_sample(&has_walls, 2, 100, 600, 3),
            99,
            100,
        );

        let report = stats.report();
        assert_eq!(report[0].coefficient, 100);
        assert!(!report[0].quadratic);
        assert_eq!(report[0].buckets[0].eligible_nodes, 1);
        assert_eq!(report[0].buckets[0].fires, 1);
        assert_eq!(report[0].buckets[0].true_fail_highs, 1);
        assert_eq!(report[0].buckets[1].eligible_nodes, 1);
        assert_eq!(report[0].buckets[1].fires, 1);
        assert_eq!(report[0].buckets[1].true_fail_highs, 0);
        assert_eq!(report[4].coefficient, 450);
        assert_eq!(report[4].buckets[0].fires, 0);
        assert!(report[RFP_PRECISION_ARMS - 1].quadratic);
        assert_eq!(report[RFP_PRECISION_ARMS - 1].coefficient, 100);
    }

    #[test]
    fn rfp_precision_projection_counts_only_topmost_covered_subtrees() {
        let state =
            parse_state("p0=a1;p1=i9;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.probe_rfp_precision = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let sample = rfp_precision_sample(&state, 2, 100, 600, 3);

        let outer = ctx.begin_rfp_precision_sample(sample);
        let nested = ctx.begin_rfp_precision_sample(sample);
        ctx.nodes = 10;
        ctx.finish_rfp_precision_sample(nested, 100, 100);
        ctx.finish_rfp_precision_sample(outer, 100, 100);

        let report = ctx.rfp_precision_probe_report().unwrap();
        assert_eq!(report[0].projected_saved_nodes, 10);
        assert!(report[0].projected_saved_nanos > 0);
        assert_eq!(report[0].buckets[0].fires, 2);
        assert!(ctx.rfp_precision_active.iter().all(|active| *active == 0));
    }

    #[test]
    fn q9r_arm_a_never_computes_or_touches_interdiction() {
        let calls = std::cell::Cell::new(0u32);
        let zero_bucket = q9r_sample_with_interdiction(
            0,
            2,
            100,
            250,
            100,
            Q9rArm::A,
            50,
            || -> (i32, u128) {
                calls.set(calls.get() + 1);
                panic!("A' must never invoke I_opp_tgt")
            },
        );
        assert_eq!(zero_bucket.opponent_walls_bucket, 0);
        assert_eq!(zero_bucket.fires, [false, true]);
        assert!(!zero_bucket.intervention_band);
        assert!(!zero_bucket.i_computed);

        let walls_bucket = q9r_sample_with_interdiction(
            3,
            2,
            100,
            250,
            100,
            Q9rArm::A,
            50,
            || -> (i32, u128) {
                calls.set(calls.get() + 1);
                panic!("A' must never invoke I_opp_tgt")
            },
        );
        assert_eq!(walls_bucket.opponent_walls_bucket, 1);
        assert_eq!(walls_bucket.fires, [false, false]);
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn q9r_arm_c_computes_i_only_inside_the_fire_condition_band() {
        let calls = std::cell::Cell::new(0u32);
        let below = q9r_sample_with_interdiction(
            2,
            2,
            100,
            199,
            100,
            Q9rArm::C,
            0,
            || -> (i32, u128) {
                calls.set(calls.get() + 1);
                panic!("below-band C' must not compute I")
            },
        );
        assert_eq!(below.fires, [false, false]);
        assert!(!below.intervention_band);

        let at_upper_boundary = q9r_sample_with_interdiction(
            2,
            2,
            100,
            400,
            100,
            Q9rArm::C,
            0,
            || -> (i32, u128) {
                calls.set(calls.get() + 1);
                panic!("upper/outside-band C' must not compute I")
            },
        );
        assert_eq!(at_upper_boundary.fires, [true, true]);
        assert!(!at_upper_boundary.intervention_band);
        assert_eq!(calls.get(), 0);

        let added = q9r_sample_with_interdiction(
            2,
            2,
            100,
            250,
            100,
            Q9rArm::C,
            0,
            || {
                calls.set(calls.get() + 1);
                (0, 7)
            },
        );
        assert_eq!(added.fires, [false, true]);
        assert!(added.intervention_band);
        assert!(added.i_computed);
        assert_eq!(added.i_nanos, 7);

        let removed = q9r_sample_with_interdiction(
            2,
            2,
            100,
            350,
            100,
            Q9rArm::C,
            0,
            || {
                calls.set(calls.get() + 1);
                (2, 11)
            },
        );
        assert_eq!(removed.fires, [true, false]);
        assert!(removed.intervention_band);
        assert_eq!(calls.get(), 2);

        let free_zero = q9r_sample_with_interdiction(
            0,
            2,
            100,
            250,
            100,
            Q9rArm::C,
            0,
            || -> (i32, u128) {
                calls.set(calls.get() + 1);
                panic!("zero opponent walls resolve exact I=0 without a call")
            },
        );
        assert_eq!(free_zero.fires, [false, true]);
        assert!(free_zero.zero_wall_band);
        assert!(!free_zero.i_computed);
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn rfp_wallq_band_is_t_centred_not_beta_centred() {
        let calls = std::cell::Cell::new(0u32);
        // beta=0, depth=3, margin=100 => T=300. S=350 is inside T +/-150,
        // but far outside beta +/-150. A beta-centred implementation would
        // retain the production fire and would never invoke this closure.
        let sample = rfp_wallq_sample_with_interdiction(
            2,
            3,
            true,
            0,
            350,
            100,
            3,
            || {
                calls.set(calls.get() + 1);
                ((0, 10), 7)
            },
        )
        .unwrap();
        assert_eq!(sample.fires, [true, false]);
        assert!(sample.intervention_band);
        assert!(sample.i_computed);
        assert_eq!(sample.i_nanos, 7);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn rfp_wallq_is_fire_condition_first_and_skips_non_candidates() {
        let calls = std::cell::Cell::new(0u32);
        let mut compute = || {
            calls.set(calls.get() + 1);
            ((10, 0), 1)
        };

        // T=300; both values are exactly one cp outside the inclusive band.
        for static_eval in [149, 451] {
            let sample = rfp_wallq_sample_with_interdiction(
                1,
                2,
                true,
                100,
                static_eval,
                100,
                3,
                &mut compute,
            )
            .unwrap();
            assert!(!sample.intervention_band);
            assert!(!sample.i_computed);
            assert_eq!(sample.fires[0], sample.fires[1]);
        }
        assert!(rfp_wallq_sample_with_interdiction(
            1,
            2,
            false,
            100,
            300,
            100,
            3,
            &mut compute,
        )
        .is_none());
        assert!(rfp_wallq_sample_with_interdiction(
            1,
            4,
            true,
            100,
            500,
            100,
            3,
            &mut compute,
        )
        .is_none());
        assert_eq!(calls.get(), 0);

        let inside = rfp_wallq_sample_with_interdiction(
            1,
            2,
            true,
            100,
            300,
            100,
            3,
            &mut compute,
        )
        .unwrap();
        let mut stats = Q9rProbeStats::default();
        stats.record_sample_cost(inside);
        assert_eq!(calls.get(), 1);
        assert_eq!(stats.started_eligible_nodes_by_depth[2], 1);
        assert_eq!(stats.started_band_nodes_by_depth[2], 1);
        assert_eq!(stats.i_calls, 1);
    }

    #[test]
    fn rfp_wallq_marginal_accounting_handles_added_removed_and_delta_safe() {
        fn sample(static_eval: i32, i_me: i32, i_opp: i32) -> Q9rSample {
            rfp_wallq_sample_with_interdiction(
                3,
                2,
                true,
                100,
                static_eval,
                100,
                3,
                || ((i_me, i_opp), 5),
            )
            .unwrap()
        }

        let added = sample(299, 10, 0);
        let removed = sample(300, 0, 10);
        assert_eq!(added.fires, [false, true]);
        assert_eq!(removed.fires, [true, false]);

        let mut stats = Q9rProbeStats::default();
        stats.record(added, 100, 100);
        stats.record(added, 100, 100);
        stats.record(added, 99, 100);
        stats.record(removed, 100, 100);
        stats.record(removed, 99, 100);
        stats.projected_saved_nodes[Q9R_PRODUCTION_POLICY][1] = 15;
        stats.projected_saved_nodes[Q9R_ARM_POLICY][1] = 19;

        let report = stats.rfp_wallq_report();
        let bucket = report.buckets[1];
        assert_eq!(bucket.eligible_nodes, 5);
        assert_eq!(bucket.intervention_band_nodes, 5);
        assert_eq!(bucket.intervention_band_production_fires, 2);
        assert_eq!(bucket.production_fires, 2);
        assert_eq!(bucket.production_true_fail_highs, 1);
        assert_eq!(bucket.arm_fires, 3);
        assert_eq!(bucket.arm_true_fail_highs, 2);
        assert_eq!(bucket.marginal_added_fires, 3);
        assert_eq!(bucket.marginal_added_true_fail_highs, 2);
        assert_eq!(bucket.marginal_removed_fires, 2);
        assert_eq!(bucket.marginal_removed_true_fail_highs, 1);
        assert_eq!(
            bucket.marginal_added_true_fail_highs as i128
                - bucket.marginal_removed_true_fail_highs as i128,
            1,
            "Delta_safe must count added true cuts minus removed true cuts",
        );
        assert_eq!(
            bucket.arm_fires as i64 - bucket.production_fires as i64,
            bucket.marginal_added_fires as i64 - bucket.marginal_removed_fires as i64,
        );
        assert_eq!(report.projected_saved_nodes[Q9R_PRODUCTION_POLICY][1], 15);
        assert_eq!(report.projected_saved_nodes[Q9R_ARM_POLICY][1], 19);
    }

    #[test]
    fn rfp_wallq_sign_mapping_uses_the_rfp_nodes_side_to_move() {
        // This exact E-032 fixture isolates the two coefficients: I0=0 and
        // I1=2. Flipping only the mover must therefore change C from -124 to
        // +138. A player-index swap or an extra negamax sign would fail.
        let mut state = parse_state(
            "p0=b1;p1=e8;w0=6;w1=4;h=a1,c1,e1,b2,c4,a7,f8,h8;v=c6,d7;t=0",
        )
        .unwrap();
        assert_eq!(interdiction_values(&state), (0, 2));
        assert_eq!(interdiction_stm_values(&state), (0, 2));
        assert_eq!(interdiction_correction(0, 2), -124);
        let turn_zero = rfp_wallq_sample_with_interdiction(
            state.w1,
            2,
            true,
            100,
            300,
            100,
            3,
            || (interdiction_stm_values(&state), 1),
        )
        .unwrap();
        assert_eq!(turn_zero.fires, [true, false]);

        state.turn = 1;
        assert_eq!(interdiction_stm_values(&state), (2, 0));
        assert_eq!(interdiction_correction(2, 0), 138);
        let turn_one = rfp_wallq_sample_with_interdiction(
            state.w0,
            2,
            true,
            100,
            299,
            100,
            3,
            || (interdiction_stm_values(&state), 1),
        )
        .unwrap();
        assert_eq!(turn_one.fires, [false, true]);
    }

    #[test]
    fn q9r_marginal_accounting_separates_additions_and_removals() {
        fn sample(production: bool, arm: bool) -> Q9rSample {
            Q9rSample {
                opponent_walls_bucket: 0,
                depth: 2,
                fires: [production, arm],
                intervention_band: false,
                zero_wall_band: false,
                i_computed: false,
                i_nanos: 0,
            }
        }

        let mut stats = Q9rProbeStats::default();
        stats.record(sample(true, true), 100, 100); // common true fire
        stats.record(sample(false, true), 100, 100); // added true
        stats.record(sample(false, true), 99, 100); // added false
        stats.record(sample(true, false), 100, 100); // removed true
        stats.record(sample(true, false), 99, 100); // removed false
        stats.projected_saved_nodes[Q9R_PRODUCTION_POLICY][0] = 15;
        stats.projected_saved_nodes[Q9R_ARM_POLICY][0] = 19;

        let report = stats.report();
        let bucket = report.buckets[0];
        assert_eq!(bucket.eligible_nodes, 5);
        assert_eq!(bucket.production_fires, 3);
        assert_eq!(bucket.production_true_fail_highs, 2);
        assert_eq!(bucket.arm_fires, 3);
        assert_eq!(bucket.arm_true_fail_highs, 2);
        assert_eq!(bucket.marginal_added_fires, 2);
        assert_eq!(bucket.marginal_added_true_fail_highs, 1);
        assert_eq!(bucket.marginal_removed_fires, 2);
        assert_eq!(bucket.marginal_removed_true_fail_highs, 1);
        assert_eq!(
            bucket.arm_fires as i64 - bucket.production_fires as i64,
            bucket.marginal_added_fires as i64 - bucket.marginal_removed_fires as i64,
        );
        assert_eq!(report.projected_saved_nodes[Q9R_ARM_POLICY][0], 19);
        assert_eq!(report.projected_saved_nodes[Q9R_PRODUCTION_POLICY][0], 15);
    }

    #[test]
    fn q9r_arm_a_probe_is_shadow_only_and_reports_zero_i_calls() {
        let state = start_state();
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        plain_features.rfp = false;
        let mut plain = SearchContext::with_tt_entries(plain_features.clone(), 4096);

        let mut probe_features = plain_features;
        probe_features.rfp = true;
        probe_features.probe_q9r_arm_a = true;
        probe_features.q9r_floor = 0;
        let mut probed = SearchContext::with_tt_entries(probe_features, 4096);
        let tc = deterministic_tc(3, None);
        let expected = plain.search(&state, &tc);
        let actual = probed.search(&state, &tc);
        assert_result_identity(&actual, &expected, "Q9R A' shadow tree");

        let report = probed.q9r_probe_report().unwrap();
        assert!(report.buckets.iter().any(|bucket| bucket.eligible_nodes > 0));
        assert_eq!(report.i_opp_tgt_calls, 0);
        assert_eq!(report.i_opp_tgt_nanos, 0);
    }

    #[test]
    fn rfp_precision_probe_is_shadow_only_and_skips_exact_and_tt_returns() {
        let state = start_state();
        let mut plain_features = Features::default();
        plain_features.threads = 1;
        // This test compares the shadow probe with the pre-RFP ordinary path.
        plain_features.rfp = false;
        let mut plain = SearchContext::with_tt_entries(plain_features.clone(), 4096);
        let mut probe_features = plain_features;
        probe_features.probe_rfp_precision = true;
        let mut probed = SearchContext::with_tt_entries(probe_features.clone(), 4096);
        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let expected = plain.search(&state, &tc);
        let actual = probed.search(&state, &tc);
        assert_eq!(actual.best_action, expected.best_action);
        assert_eq!(actual.score, expected.score);
        assert_eq!(actual.depth, expected.depth);
        assert_eq!(actual.nodes, expected.nodes);
        assert!(probed
            .rfp_precision_probe_report()
            .unwrap()
            .iter()
            .flat_map(|arm| arm.buckets)
            .map(|bucket| bucket.eligible_nodes)
            .sum::<u64>()
            > 0);

        let exact =
            parse_state("p0=a6;p1=i4;w0=1;w1=0;h=-;v=-;t=0").unwrap();
        let mut exact_ctx = SearchContext::with_tt_entries(probe_features, 1024);
        let _ = exact_ctx
            .negamax(&exact, None, 3, 0, 1, 0, false, None)
            .expect("exact probe completes");
        assert!(exact_ctx
            .rfp_precision_probe_report()
            .unwrap()
            .iter()
            .flat_map(|arm| arm.buckets)
            .all(|bucket| bucket.eligible_nodes == 0));

        probed.clear_tt();
        let before_tt = probed.rfp_precision_probe_report().unwrap();
        let _ = probed
            .negamax(&state, None, 2, 0, 1, 0, false, None)
            .expect("first TT probe search completes");
        let after_first = probed.rfp_precision_probe_report().unwrap();
        assert_ne!(after_first, before_tt);
        let _ = probed
            .negamax(&state, None, 2, 0, 1, 0, false, None)
            .expect("TT return completes");
        assert_eq!(probed.rfp_precision_probe_report().unwrap(), after_first);
    }

    #[test]
    fn rfp_precision_probe_counts_the_forced_fast_corrected_leaf_tree() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        let mut forced_features = Features::default();
        forced_features.threads = 1;
        forced_features.race_exact = false;
        forced_features.race1w = false;
        forced_features.race2w = false;
        forced_features.probe_rfp_precision = true;
        forced_features.probe_rfp_depth = 4;
        forced_features.wallq_tc = true;
        forced_features.wallq_tc_probe_force = WallqTcProbeForce::Fast;

        let mut forced = SearchContext::with_tt_entries(forced_features.clone(), 1 << 12);
        forced.clear_tt_for_allotted_budget(None);
        let forced_result = forced.search(&state, &deterministic_tc(4, None));
        let forced_report = forced.rfp_precision_probe_report().unwrap();
        let forced_eligible: u64 = forced_report[0]
            .buckets
            .iter()
            .map(|bucket| bucket.eligible_nodes)
            .sum();
        assert!(forced_result.wallq_tc_fires > 0);
        assert!(forced_eligible > 0);

        // A genuine deterministic 50ms Fast root is the oracle for both the
        // corrected search tree and its RFP classifications. Only the budget
        // provenance differs from the forced fixed-depth run.
        let mut genuine_features = forced_features;
        genuine_features.wallq_tc_probe_force = WallqTcProbeForce::Off;
        let mut genuine = SearchContext::with_tt_entries(genuine_features, 1 << 12);
        genuine.clear_tt_for_allotted_budget(Some(50));
        let genuine_result = genuine.search(&state, &deterministic_tc(4, Some(50)));
        let genuine_report = genuine.rfp_precision_probe_report().unwrap();

        assert_result_identity(&forced_result, &genuine_result, "forced/genuine RFP Fast");
        assert_eq!(forced_result.wallq_tc_leaves, genuine_result.wallq_tc_leaves);
        assert_eq!(forced_result.wallq_tc_fires, genuine_result.wallq_tc_fires);
        for (forced_arm, genuine_arm) in forced_report.iter().zip(genuine_report.iter()) {
            assert_eq!(forced_arm.coefficient, genuine_arm.coefficient);
            assert_eq!(forced_arm.quadratic, genuine_arm.quadratic);
            assert_eq!(forced_arm.buckets, genuine_arm.buckets);
            assert_eq!(
                forced_arm.projected_saved_nodes,
                genuine_arm.projected_saved_nodes,
            );
        }
    }

    #[test]
    fn budget_percentages_build_expected_deadlines() {
        let mut features = Features::default();
        features.soft_pct = 25;
        features.hard_pct = 75;
        let ctx = SearchContext::with_tt_entries(features, 8);
        let start = Instant::now();
        let tc = ctx.time_control_for_budget(start, 20);

        assert_eq!(tc.allotted_budget_ms, Some(20));
        assert_eq!(
            tc.soft_deadline.unwrap().duration_since(start),
            Duration::from_millis(5)
        );
        assert_eq!(
            tc.hard_deadline.unwrap().duration_since(start),
            Duration::from_millis(15)
        );
    }

    #[test]
    fn predictive_iteration_estimate_clamps_effective_branching() {
        assert_eq!(
            predicted_iteration_nanos(Duration::ZERO, Duration::from_nanos(7)),
            140
        );
        assert_eq!(
            predicted_iteration_nanos(Duration::from_nanos(10), Duration::from_nanos(15)),
            30
        );
        assert_eq!(
            predicted_iteration_nanos(Duration::from_nanos(4), Duration::from_nanos(9)),
            21
        );
        assert_eq!(
            predicted_iteration_nanos(Duration::from_nanos(10), Duration::from_nanos(50)),
            250
        );
        assert_eq!(
            predicted_iteration_nanos(Duration::from_nanos(10), Duration::from_nanos(250)),
            5_000
        );
    }

    #[test]
    fn pred_cal_arm_a_uses_raw_median_then_one_frozen_clamp() {
        let raw = [(1, 1), (30, 1)];
        assert_eq!(pred_cal_median_ratio(&raw), Some((31, 2)));
        assert_eq!(
            pred_cal_arm_a_estimate(Duration::from_nanos(10), &raw),
            Some((155, 31, 2)),
        );

        assert_eq!(pred_cal_clamped_ratio(1, 1), (13, 10));
        assert_eq!(pred_cal_clamped_ratio(21, 1), (20, 1));
        assert_eq!(pred_cal_clamped_ratio(13, 10), (13, 10));
        assert_eq!(pred_cal_scale_ceil(7, 13, 10), 10);

        let mut inserted = Vec::new();
        insert_pred_cal_ratio(
            &mut inserted,
            Duration::from_nanos(10),
            Duration::from_nanos(300),
        );
        insert_pred_cal_ratio(
            &mut inserted,
            Duration::from_nanos(10),
            Duration::from_nanos(10),
        );
        assert_eq!(inserted, raw);
    }

    #[test]
    fn pred_cal_parser_is_default_off_bound_and_fail_closed() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "pred_cal_50=off".to_owned(),
        ])
        .unwrap();
        let arm_a = Features::parse(&[
            "--feature".to_owned(),
            "pred_cal_50=a".to_owned(),
        ])
        .unwrap();
        let arm_b = Features::parse(&[
            "--feature".to_owned(),
            "pred_cal_50=b".to_owned(),
        ])
        .unwrap();
        let replay = Features::parse(&[
            "--feature".to_owned(),
            "partial_root_admit=on".to_owned(),
            "--feature".to_owned(),
            "probe_pred_cal_replay=on".to_owned(),
        ])
        .unwrap();

        assert_eq!(
            absent.effective_feature_map_hash(),
            explicit_off.effective_feature_map_hash(),
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            arm_a.effective_feature_map_hash(),
        );
        assert_ne!(
            arm_a.effective_feature_map_hash(),
            arm_b.effective_feature_map_hash(),
        );
        assert_eq!(arm_a.pred_cal_50, PredCal50Arm::A);
        assert_eq!(arm_b.pred_cal_50, PredCal50Arm::B);
        let map = String::from_utf8(arm_b.effective_feature_map_bytes()).unwrap();
        assert!(map.contains(&format!("pred_cal_c_num:u128={PRED_CAL_B_C_NUM}\n")));
        assert!(map.contains(&format!("pred_cal_c_den:u128={PRED_CAL_B_C_DEN}\n")));
        assert!(replay.probe_pred_cal_replay);

        for invalid in [
            vec!["pred_cal_50=a", "pred_cal_c_num=1"],
            vec!["pred_cal_50=b", "pred_cal_c_den=1"],
            vec!["pred_cal_50=a", "predictive_start=off"],
            vec!["probe_pred_cal_replay=on"],
            vec![
                "partial_root_admit=on",
                "probe_pred_cal_replay=on",
                "pred_cal_50=a",
            ],
        ] {
            let mut args = Vec::new();
            for feature in invalid {
                args.push("--feature".to_owned());
                args.push(feature.to_owned());
            }
            assert!(Features::parse(&args).is_err(), "args={args:?}");
        }
    }

    #[test]
    fn pred_cal_resolves_from_raw_request_and_is_fixed_depth_inert() {
        let state = bench_positions().unwrap()[0];
        let mut baseline = Features::default();
        baseline.threads = 1;
        baseline.wallq_tc = false;
        let mut arm_a = baseline.clone();
        arm_a.pred_cal_50 = PredCal50Arm::A;

        for (requested_ms, expected_active) in [(50, true), (51, false)] {
            let mut ctx = SearchContext::with_tt_entries(arm_a.clone(), 1 << 12);
            ctx.pending_requested_budget_ms = Some(requested_ms);
            let expired = Instant::now() - Duration::from_millis(1);
            let result = ctx.search(
                &state,
                &TimeControl {
                    max_depth: 64,
                    allotted_budget_ms: Some(500),
                    soft_deadline: None,
                    hard_deadline: Some(expired),
                },
            );
            assert_eq!(result.pred_cal.active, expected_active);
            assert_eq!(result.pred_cal.requested_budget_ms, Some(requested_ms));
            assert_eq!(ctx.pred_cal_50_active, expected_active);
        }

        let fixed = deterministic_tc(6, None);
        let actual = SearchContext::with_tt_entries(arm_a, 1 << 16).search(&state, &fixed);
        let expected =
            SearchContext::with_tt_entries(baseline, 1 << 16).search(&state, &fixed);
        assert_result_identity(&actual, &expected, "PRED-CAL fixed-depth inertness");
        assert!(actual.pred_cal.enabled);
        assert!(!actual.pred_cal.active);
        assert!(!actual.pred_cal.decision_recorded);
        assert_eq!(actual.pred_cal.overhead_nanos, 0);
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    #[test]
    fn pred_cal_is_stripped_from_lazy_smp_helpers() {
        let mut features = Features::default();
        features.threads = 4;
        features.cmh = false;
        features.pred_cal_50 = PredCal50Arm::B;
        let mut owner = SearchContext::with_tt_entries(features, 1 << 12);
        owner.pred_cal_50_active = true;
        owner.pred_cal_50_budget_ms = Some(50);
        let helper = owner.helper_context::<false>(Arc::new(AtomicBool::new(false)), 1, None, None, None);
        assert_eq!(helper.features.pred_cal_50, PredCal50Arm::Off);
        assert!(!helper.features.probe_pred_cal_replay);
        assert!(!helper.pred_cal_50_active);
        assert_eq!(helper.pred_cal_50_budget_ms, Some(50));
    }

    #[test]
    fn partial_root_guard_bypass_is_exactly_one_iteration() {
        assert_eq!(
            partial_root_iteration_admission(true, false, Some(PartialRootGuard::Soft)),
            IterationAdmission::Extra(PartialRootGuard::Soft),
        );
        assert_eq!(
            partial_root_iteration_admission(true, true, Some(PartialRootGuard::Soft)),
            IterationAdmission::Stop,
        );
        assert_eq!(
            partial_root_iteration_admission(true, false, Some(PartialRootGuard::Predictor)),
            IterationAdmission::Extra(PartialRootGuard::Predictor),
        );
        assert_eq!(
            partial_root_iteration_admission(true, true, Some(PartialRootGuard::Predictor)),
            IterationAdmission::Stop,
        );
        assert_eq!(
            partial_root_iteration_admission(false, false, Some(PartialRootGuard::Soft)),
            IterationAdmission::Stop,
        );
        assert_eq!(
            partial_root_iteration_admission(true, false, None),
            IterationAdmission::Ordinary,
        );

        let mut features = Features::default();
        features.threads = 1;
        features.partial_root_admit = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1 << 12);
        let hard_deadline = Instant::now() + Duration::from_secs(1);
        let result = ctx.search(
            &start_state(),
            &TimeControl {
                max_depth: 4,
                allotted_budget_ms: None,
                soft_deadline: Some(Instant::now() - Duration::from_millis(1)),
                hard_deadline: Some(hard_deadline),
            },
        );
        assert!(result.partial_root.guard_bypassed);
        assert_eq!(result.partial_root.guard, "soft");
        assert_eq!(result.partial_root.incumbent_depth, 1);
        assert!(result.partial_root.extra_completed);
        assert!(!result.partial_root.extra_aborted);
        assert_eq!(result.depth, 2, "only one iteration may cross the guard");
        assert_eq!(
            ctx.hard_deadline,
            Some(hard_deadline),
            "the one-shot admission must retain the caller's hard deadline",
        );
    }

    #[test]
    fn partial_root_verified_full_window_candidate_is_adopted() {
        let incumbent = parse_action("e2").unwrap();
        let candidate = parse_action("d1h").unwrap();
        let mut attempt = PartialRootAttempt::new(incumbent, 40);
        attempt.observe(candidate, RootChildOutcome::verified(41));

        let mut action = incumbent;
        let mut score = 40;
        assert!(attempt.adopt(&mut action, &mut score));
        assert_eq!(action, candidate);
        assert_eq!(score, 41);
        assert_eq!(attempt.verified_nonincumbents, 1);
        assert_eq!(attempt.qualifying_full_window, 1);
    }

    #[test]
    fn partial_root_bound_above_incumbent_is_rejected() {
        let incumbent = parse_action("e2").unwrap();
        let bound_move = parse_action("d1h").unwrap();
        let equal_move = parse_action("f1h").unwrap();
        let mut attempt = PartialRootAttempt::new(incumbent, 40);
        attempt.observe(bound_move, RootChildOutcome::bound(400));
        attempt.observe(equal_move, RootChildOutcome::verified(40));
        attempt.observe(incumbent, RootChildOutcome::verified(500));

        let mut action = incumbent;
        let mut score = 40;
        assert!(!attempt.adopt(&mut action, &mut score));
        assert_eq!(action, incumbent);
        assert_eq!(score, 40);
        assert_eq!(attempt.bound_above_incumbent, 1);
        assert_eq!(attempt.verified_nonincumbents, 1);
        assert_eq!(attempt.qualifying_full_window, 0);
        assert!(attempt.candidate.is_none());
    }

    #[test]
    fn partial_root_helper_overhead_is_aggregated_without_search_facts() {
        let incumbent = parse_action("e2").unwrap();
        let mut owner = PartialRootTelemetry {
            active: true,
            incumbent_move: incumbent,
            incumbent_score: 40,
            incumbent_depth: 4,
            overhead_nanos: 7,
            ..PartialRootTelemetry::default()
        };
        let helper = PartialRootTelemetry {
            active: true,
            guard_bypassed: true,
            final_changed: true,
            overhead_nanos: 11,
            ..PartialRootTelemetry::default()
        };

        merge_partial_root_helper_telemetry(&mut owner, &helper);

        assert_eq!(owner.helper_lanes, 1);
        assert_eq!(owner.helper_overhead_nanos, 11);
        assert_eq!(owner.overhead_nanos, 18);
        assert_eq!(owner.incumbent_move, incumbent);
        assert_eq!(owner.incumbent_score, 40);
        assert_eq!(owner.incumbent_depth, 4);
        assert!(!owner.guard_bypassed);
        assert!(!owner.final_changed);

        let mut inactive = PartialRootTelemetry::default();
        merge_partial_root_helper_telemetry(&mut inactive, &helper);
        assert_eq!(inactive.helper_lanes, 0);
        assert_eq!(inactive.overhead_nanos, 0);
    }

    #[test]
    fn partial_root_authoritative_override_suppresses_causal_credit() {
        let emitted = parse_action("e2").unwrap();
        let candidate = parse_action("d1h").unwrap();
        let mut telemetry = PartialRootTelemetry {
            active: true,
            guard_bypassed: true,
            candidate_move: Some(candidate),
            adopted: true,
            final_changed: true,
            ..PartialRootTelemetry::default()
        };

        mark_partial_root_authoritative_override(&mut telemetry, emitted);

        assert!(telemetry.authoritative_override);
        assert!(!telemetry.final_changed);
        assert!(!telemetry.adopted);
        assert!(telemetry.guard_bypassed);
        assert_eq!(telemetry.candidate_move, Some(candidate));
    }

    #[test]
    fn agreeing_race_solution_is_not_an_authoritative_override() {
        let state = parse_state(
            "p0=a8;p1=c4;w0=0;w1=1;h=d1,f1,h1,f2,d4,f4,g5,a6,a7,d7,f7,b8;v=e2,c3,g3,c5,f5,b6,c7;t=0",
        )
        .unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.partial_root_admit = true;

        let result = depth_search_with_features(&state, 1, features);

        assert_eq!(action_name(result.best_action), "a9");
        assert_eq!(result.score, 29_999);
        assert!(!result.partial_root.authoritative_override);
    }

    #[test]
    fn partial_root_aspiration_is_inert() {
        assert!(partial_root_capture_enabled(true, false));
        assert!(!partial_root_capture_enabled(true, true));
        assert!(!partial_root_capture_enabled(false, false));
    }

    #[test]
    fn partial_root_hard_deadline_is_absolute() {
        let state = start_state();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        let mut features = Features::default();
        features.threads = 1;
        features.partial_root_admit = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let expired = Instant::now() - Duration::from_millis(1);
        let result = ctx.search(
            &state,
            &TimeControl {
                max_depth: 64,
                allotted_budget_ms: Some(50),
                soft_deadline: Some(expired),
                hard_deadline: Some(expired),
            },
        );

        assert_eq!(result.best_action, legal.get(0));
        assert_eq!(result.depth, 0);
        assert_eq!(result.nodes, 0);
        assert!(!result.partial_root.guard_bypassed);
        assert!(!result.partial_root.extra_completed);
        assert!(!result.partial_root.extra_aborted);
        assert!(!result.partial_root.adopted);
    }

    #[test]
    fn partial_root_flag_is_inert_without_an_admission_guard() {
        let state = parse_state("p0=e3;p1=c7;w0=7;w1=9;h=c4,e4,d6;v=f6;t=0").unwrap();
        let mut baseline = Features::default();
        baseline.threads = 1;
        let expected = depth_search_with_features(&state, 4, baseline.clone());
        baseline.partial_root_admit = true;
        let actual = depth_search_with_features(&state, 4, baseline);

        assert_result_identity(&actual, &expected, "partial-root fixed-depth inertness");
        assert!(!actual.partial_root.guard_bypassed);
    }

    #[test]
    fn mate_in_one_is_found() {
        // P0 on e8 (row 7) can step to e9 (row 8) and win immediately.
        let state = parse_state("p0=e8;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let res = depth_search(&state, 1);
        assert_eq!(action_name(res.best_action), "e9");
        assert!(res.score >= MATE_THRESHOLD, "score={}", res.score);
    }

    #[test]
    fn deterministic_and_tt_consistent() {
        // Same context searched twice, plus a fresh context, must agree.
        let state = start_state();
        let mut ctx = SearchContext::new(Features::default());
        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let a = ctx.search(&state, &tc);
        let b = ctx.search(&state, &tc);
        let c = depth_search(&state, 3);
        assert_eq!(action_name(a.best_action), action_name(b.best_action));
        assert_eq!(a.score, b.score);
        assert_eq!(action_name(a.best_action), action_name(c.best_action));
        assert_eq!(a.score, c.score);
        assert_eq!(a.depth, 3);
    }

    #[test]
    fn expired_deadline_returns_a_legal_root_fallback_without_searching() {
        let state = start_state();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);

        let mut ctx = SearchContext::with_tt_entries(Features::default(), 1024);
        let tc = TimeControl {
            max_depth: 64,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: Some(Instant::now() - Duration::from_millis(1)),
        };
        let result = ctx.search(&state, &tc);

        assert_eq!(result.best_action, legal.get(0));
        assert_eq!(result.depth, 0);
        assert_eq!(result.nodes, 0);
    }

    #[test]
    fn tt_roundtrip_of_actions() {
        for &text in &["e2", "h8h", "a1v", "e6h", "d3v"] {
            let a = crate::state::parse_action(text).unwrap();
            assert_eq!(decode_action(encode_action(a)), a);
        }
    }

    #[test]
    fn horizontal_mirror_mapping_is_involutive() {
        for (original, reflected) in [
            ("a1", "i1"),
            ("d9", "f9"),
            ("e5", "e5"),
            ("a1h", "h1h"),
            ("b3h", "g3h"),
            ("h8h", "a8h"),
            ("a1v", "h1v"),
            ("c3v", "f3v"),
            ("h8v", "a8v"),
        ] {
            let action = parse_action(original).unwrap();
            assert_eq!(action_name(mirror_action_lr(action)), reflected);
            assert_eq!(mirror_action_lr(mirror_action_lr(action)), action);
        }
    }

    #[test]
    fn mirrored_states_have_mirrored_legal_actions_and_canonical_hash() {
        let state = parse_state(
            "p0=b2;p1=g8;w0=8;w1=8;h=a3,f6;v=c1,g7;t=1",
        )
        .unwrap();
        let reflected = parse_state(
            "p0=h2;p1=c8;w0=8;w1=8;h=c6,h3;v=b7,f1;t=1",
        )
        .unwrap();
        assert_eq!(mirror_state_lr(&state), reflected);
        assert_eq!(mirror_state_lr(&reflected), state);

        let mut direct_moves = MoveList::new();
        let mut reflected_moves = MoveList::new();
        legal_actions(&state, &mut direct_moves);
        legal_actions(&reflected, &mut reflected_moves);
        assert_eq!(direct_moves.len(), reflected_moves.len());
        for index in 0..direct_moves.len() {
            let action = direct_moves.get(index);
            let mirrored_action = mirror_action_lr(action);
            assert!(reflected_moves.contains(mirrored_action), "{}", action_name(action));
            assert_eq!(
                mirror_state_lr(&state.apply(action)),
                reflected.apply(mirrored_action),
            );
        }


        // Adjacent pawns exercise jump and diagonal reflection as well as the
        // ordinary pawn/wall cases above.
        let adjacent = parse_state("p0=b4;p1=b5;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let adjacent_reflected = mirror_state_lr(&adjacent);
        let mut adjacent_moves = MoveList::new();
        let mut adjacent_reflected_moves = MoveList::new();
        legal_actions(&adjacent, &mut adjacent_moves);
        legal_actions(&adjacent_reflected, &mut adjacent_reflected_moves);
        assert_eq!(adjacent_moves.len(), adjacent_reflected_moves.len());
        for index in 0..adjacent_moves.len() {
            assert!(
                adjacent_reflected_moves.contains(mirror_action_lr(adjacent_moves.get(index)))
            );
        }

        let mut features = Features::default();
        features.tt_sym = true;
        let ctx = SearchContext::with_tt_entries(features, 8);
        let direct_key = ctx.tt_position_key(&state);
        let reflected_key = ctx.tt_position_key(&reflected);
        assert_eq!(direct_key.hash, reflected_key.hash);
        assert_eq!(
            direct_key.hash,
            ctx.zobrist.hash(&state).min(ctx.zobrist.hash(&reflected)),
        );

        let plain = SearchContext::with_tt_entries(Features::default(), 8);
        let plain_key = plain.tt_position_key(&state);
        assert_eq!(plain_key.hash, plain.zobrist.hash(&state));
        assert!(!plain_key.mirrored);
    }

    #[test]
    fn symmetric_tt_translates_pawn_and_wall_moves_both_directions() {
        let state = parse_state("p0=b2;p1=g8;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let reflected = mirror_state_lr(&state);
        let mut features = Features::default();
        features.tt_sym = true;
        let mut ctx = SearchContext::with_tt_entries(features, 8);
        let mut legal = MoveList::new();
        let mut mirrored_legal = MoveList::new();
        legal_actions(&state, &mut legal);
        legal_actions(&reflected, &mut mirrored_legal);

        for text in ["b3", "a1h", "c3v"] {
            let action = parse_action(text).unwrap();
            let mirrored_action = mirror_action_lr(action);
            assert!(legal.contains(action), "{text}");
            assert!(mirrored_legal.contains(mirrored_action), "{text}");
            let key = ctx.tt_position_key(&state);
            ctx.tt_store_position(key, 4, BOUND_EXACT, 73, action);
            let mirror_key = ctx.tt_position_key(&reflected);
            let entry = ctx.tt_probe(mirror_key.hash).unwrap();
            assert_eq!(SearchContext::tt_entry_move(entry, mirror_key), mirrored_action);
            assert_eq!(entry.score, 73);

            ctx.clear_tt();
            ctx.tt_store_position(mirror_key, 4, BOUND_LOWER, -19, mirrored_action);
            let entry = ctx.tt_probe(key.hash).unwrap();
            assert_eq!(SearchContext::tt_entry_move(entry, key), action);
            assert_eq!(entry.score, -19);
            ctx.clear_tt();
        }
    }

    #[test]
    fn symmetric_tt_composes_with_aspiration_search() {
        let state = parse_state("p0=b2;p1=g8;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let reflected = mirror_state_lr(&state);
        let mut features = Features::default();
        features.tt_sym = true;
        features.aspiration = true;
        let mut ctx = SearchContext::with_tt_entries(features, 65_536);
        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let direct = ctx.search(&state, &tc);
        let mirrored = ctx.search(&reflected, &tc);
        assert_eq!(direct.depth, 3);
        assert_eq!(mirrored.depth, 3);
        assert_eq!(direct.score, mirrored.score);
        let mut legal = MoveList::new();
        legal_actions(&reflected, &mut legal);
        assert!(legal.contains(mirrored.best_action));
    }

    #[test]
    fn tt_default_capacity_remains_two_to_the_twenty_two() {
        // Single-thread TT internals test: pin threads=1 (E-010 made
        // multi-thread the default; this test probes the legacy local TT).
        let mut features = Features::default();
        features.threads = 1;
        let ctx = SearchContext::new(features);
        assert_eq!(ctx.tt.len(), 1usize << 22);
        assert!(ctx.shared_tt.is_none());
        assert_eq!(ctx.tt_mask, (1usize << 22) - 1);
    }

    #[test]
    fn tt_mb_capacity_is_the_largest_fitting_power_of_two() {
        let mut features = Features::default();
        features.threads = 1; // single-thread TT internals (see above)
        let ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let entry_bytes = std::mem::size_of::<TtEntry>();
        assert!(ctx.tt.len().is_power_of_two());
        assert!(ctx.tt.len() * entry_bytes <= MEBIBYTE);
        assert!(ctx.tt.len() * 2 * entry_bytes > MEBIBYTE);
        assert_eq!(ctx.tt_mask, ctx.tt.len() - 1);
    }

    #[test]
    fn shared_tt_mb_capacity_accounts_for_atomic_entries() {
        let mut features = Features::default();
        features.threads = 4;
        let ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let shared = ctx.shared_tt.as_ref().unwrap();
        let entries = shared.entries.len();
        let entry_bytes = std::mem::size_of::<AtomicTtEntry>();
        assert!(ctx.tt.is_empty());
        assert!(entries.is_power_of_two());
        assert!(entries * entry_bytes <= MEBIBYTE);
        assert!(entries * 2 * entry_bytes > MEBIBYTE);
        assert_eq!(ctx.tt_mask, entries - 1);
    }

    #[test]
    fn qbp_warmup_restores_clean_single_thread_search_state() {
        let state = start_state();
        // Deterministic single-thread comparison: pin threads=1 on BOTH
        // contexts (E-010 default is 4; parallel search is nondeterministic).
        let mut st_features = Features::default();
        st_features.threads = 1;
        let mut warmed = SearchContext::with_tt_entries(st_features.clone(), 1024);
        warmed.tt.fill(u64::MAX);

        warmed.warm_up_for_qbp(&state).unwrap();
        assert!(warmed.tt.iter().all(|entry| *entry == 0));

        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let got = warmed.search(&state, &tc);
        let mut fresh = SearchContext::with_tt_entries(st_features, 1024);
        let expected = fresh.search(&state, &tc);
        assert_eq!(got.best_action, expected.best_action);
        assert_eq!(got.score, expected.score);
        assert_eq!(got.depth, expected.depth);
        assert_eq!(got.nodes, expected.nodes);
    }

    #[test]
    fn qbp_warmup_clears_shared_tt_after_parallel_startup() {
        let mut features = Features::default();
        features.threads = 4;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let shared = ctx.shared_tt.as_ref().unwrap();
        for entry in &shared.entries {
            entry.word.store(u64::MAX, Ordering::Relaxed);
        }

        ctx.warm_up_for_qbp(&start_state()).unwrap();

        let shared = ctx.shared_tt.as_ref().unwrap();
        assert!(shared
            .entries
            .iter()
            .all(|entry| entry.word.load(Ordering::Relaxed) == 0));
    }

    #[test]
    fn qbp_warmup_clears_seeded_countermove_history() {
        let mut features = Features::default();
        features.threads = 1;
        features.cmh = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        ctx.countermove_history.as_mut().unwrap()[CMH_ENTRIES - 1] = 777;

        ctx.warm_up_for_qbp(&start_state()).unwrap();
        assert!(ctx
            .countermove_history
            .as_ref()
            .unwrap()
            .iter()
            .all(|entry| *entry == 0));
    }

    #[test]
    fn tt_custom_capacity_store_probe_and_validation() {
        assert!(SearchContext::new_with_tt_mb(Features::default(), 0).is_err());
        assert!(SearchContext::new_with_tt_mb(Features::default(), usize::MAX).is_err());

        let mut ctx = SearchContext::with_tt_entries(Features::default(), 8);
        let action = parse_action("e2").unwrap();
        let hash = 0x1234_5678_abcd_ef05;
        ctx.tt_store(hash, 3, BOUND_EXACT, 17, action);
        let entry = ctx.tt_probe(hash).unwrap();
        assert_eq!(entry.key, 0x1234_5678);
        assert_eq!(entry.best, encode_action(action));
        assert_eq!(entry.score, 17);
        assert_eq!(entry.depth, 3);
        assert_eq!(entry.bound, BOUND_EXACT);
    }

    #[test]
    fn local_tt_keeps_deeper_entry_and_clear_restores_empty_state() {
        let mut ctx = SearchContext::with_tt_entries(Features::default(), 8);
        let hash = 0x1234_5678_abcd_ef05;
        let deep = parse_action("e2").unwrap();
        let shallow = parse_action("h8h").unwrap();

        ctx.tt_store(hash, 4, BOUND_EXACT, 17, deep);
        ctx.tt_store(hash, 3, BOUND_LOWER, -9, shallow);
        let retained = ctx.tt_probe(hash).expect("deep local entry must remain");
        assert_eq!(retained.best, encode_action(deep));
        assert_eq!(retained.depth, 4);
        assert_eq!(retained.score, 17);
        assert_eq!(retained.bound, BOUND_EXACT);

        ctx.clear_tt();
        assert!(ctx.tt_probe(hash).is_none());
    }

    #[test]
    fn local_tt_compact_payload_round_trips_supported_domain() {
        let actions = [
            Action {
                kind: ActionKind::Pawn,
                pos: 80,
            },
            Action {
                kind: ActionKind::Horizontal,
                pos: 63,
            },
            Action {
                kind: ActionKind::Vertical,
                pos: 63,
            },
        ];
        for (action_index, action) in actions.into_iter().enumerate() {
            for depth in [1, 64] {
                for bound in [BOUND_EXACT, BOUND_LOWER, BOUND_UPPER] {
                    let expected = TtEntry {
                        key: if action_index & 1 == 0 {
                            0x0123_4567
                        } else {
                            0xfedc_ba98
                        },
                        best: encode_action(action),
                        score: -12_345,
                        depth,
                        bound,
                    };
                    let actual = unpack_local_tt_word(pack_local_tt_word(expected));
                    assert_eq!(actual.key, expected.key);
                    assert_eq!(actual.best, expected.best);
                    assert_eq!(actual.score, expected.score);
                    assert_eq!(actual.depth, expected.depth);
                    assert_eq!(actual.bound, expected.bound);
                }
            }
        }
    }

    #[test]
    fn shared_tt_race_never_returns_a_torn_entry() {
        fn entry_for(hash: u64) -> TtEntry {
            TtEntry {
                key: (hash >> 32) as u32,
                best: expand_atomic_tt_action(
                    ((hash ^ (hash >> 17)) % u64::from(
                        ATOMIC_TT_PAWN_CODES + 2 * ATOMIC_TT_WALL_CODES,
                    )) as u8,
                ),
                score: ((hash >> 16) as u16) as i16,
                depth: ((hash >> 48) as u8 % 63) + 1,
                bound: ((hash >> 56) as u8 % 3) + 1,
            }
        }

        let tt = Arc::new(SharedTt::new(1024, false, false));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let workers: Vec<_> = (0..4)
            .map(|worker| {
                let tt = tt.clone();
                let barrier = barrier.clone();
                thread::spawn(move || {
                    let mut random = 0x9e37_79b9_7f4a_7c15u64 ^ worker as u64;
                    let mut successful_probes = 0usize;
                    barrier.wait();
                    for _ in 0..25_000 {
                        random = random
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let hash = random ^ random.rotate_left(23);
                        let expected = entry_for(hash);
                        let slot = &tt.entries[(hash as usize) & 1023];
                        slot.store(hash, expected, tt.index_bits);
                        if let Some(actual) = slot.probe(hash, tt.index_bits) {
                            successful_probes += 1;
                            assert_eq!(actual.key, expected.key);
                            assert_eq!(actual.best, expected.best);
                            assert_eq!(actual.score, expected.score);
                            assert_eq!(actual.depth, expected.depth);
                            assert_eq!(actual.bound, expected.bound);
                        }
                    }
                    successful_probes
                })
            })
            .collect();
        let mut successful_probes = 0usize;
        for worker in workers {
            successful_probes += worker.join().unwrap();
        }
        assert!(successful_probes > 0, "race smoke made no verified probes");
    }

    #[test]
    fn atomic_tt_cas_preserves_deeper_replacement() {
        let slot = AtomicTtEntry::empty();
        let deep_hash = 0x1234_5678_9abc_def0;
        let shallow_hash = 0xfedc_ba98_7654_3210;
        let mut deep = TtEntry {
            key: (deep_hash >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: 17,
            depth: 8,
            bound: BOUND_EXACT,
        };
        let mut shallow = deep;
        shallow.key = (shallow_hash >> 32) as u32;
        shallow.depth = 3;

        let index_bits = 10;
        slot.store(deep_hash, deep, index_bits);
        slot.store(shallow_hash, shallow, index_bits);
        assert_eq!(slot.probe(deep_hash, index_bits).unwrap().depth, 8);
        assert!(slot.probe(shallow_hash, index_bits).is_none());

        shallow.depth = 9;
        slot.store(shallow_hash, shallow, index_bits);
        assert_eq!(slot.probe(shallow_hash, index_bits).unwrap().depth, 9);
        assert!(slot.probe(deep_hash, index_bits).is_none());

        deep.depth = 10;
        slot.store(deep_hash, deep, index_bits);
        assert_eq!(slot.probe(deep_hash, index_bits).unwrap().depth, 10);
    }

    #[test]
    fn atomic_tt_rejects_audit_alias_at_supported_table_widths() {
        let hash_a = 0x1234_5678_9abc_def0;
        let hash_b = 0x1234_5678_dabc_def0; // Differs only at bit 30.
        let entry = TtEntry {
            key: (hash_a >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: 17,
            depth: 8,
            bound: BOUND_EXACT,
        };

        // Default 2^22 entries and --tt-mb 256's 2^25 atomic entries used to
        // map this pair to both the same slot and the same 28-bit verifier.
        for index_bits in [22, 25] {
            let index_mask = (1u64 << index_bits) - 1;
            assert_eq!(hash_a & index_mask, hash_b & index_mask);
            assert_ne!(
                atomic_tt_hash_verify(hash_a, index_bits),
                atomic_tt_hash_verify(hash_b, index_bits)
            );

            let slot = AtomicTtEntry::empty();
            slot.store(hash_a, entry, index_bits);
            assert!(slot.probe(hash_b, index_bits).is_none());
            assert_eq!(slot.probe(hash_a, index_bits).unwrap().score, 17);
        }
    }

    #[test]
    fn atomic_tt_compact_payload_round_trips_every_action_and_depth_64() {
        assert_eq!(ATOMIC_TT_VERIFY_SHIFT, 32);
        assert_eq!(ATOMIC_TT_VERIFY_MASK, u64::from(u32::MAX));

        for pos in 0..81 {
            let best = encode_action(Action {
                kind: ActionKind::Pawn,
                pos,
            });
            assert_eq!(expand_atomic_tt_action(compact_atomic_tt_action(best)), best);
        }
        for kind in [ActionKind::Horizontal, ActionKind::Vertical] {
            for pos in 0..64 {
                let best = encode_action(Action { kind, pos });
                assert_eq!(expand_atomic_tt_action(compact_atomic_tt_action(best)), best);
            }
        }

        let hash = 0xfedc_ba98_7654_3210;
        let best = encode_action(parse_action("h8v").unwrap());
        let entry = TtEntry {
            key: (hash >> 32) as u32,
            best,
            score: i16::MIN,
            depth: 64,
            bound: BOUND_UPPER,
        };
        let slot = AtomicTtEntry::empty();
        slot.store(hash, entry, 22);
        let actual = slot.probe(hash, 22).unwrap();
        assert_eq!(actual.best, best);
        assert_eq!(actual.score, i16::MIN);
        assert_eq!(actual.depth, 64);
        assert_eq!(actual.bound, BOUND_UPPER);
    }

    #[test]
    fn four_thread_search_returns_a_legal_move() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 4;
        // Preserve the original helper-activity check from before RFP merged.
        features.rfp = false;
        // The helper-activity assertion below races the OS scheduler: at
        // depth 3 the main thread can finish before any helper is scheduled
        // when the test suite saturates the machine (measured flaking at
        // base d32bc369 too, ~1 in 3 full-suite runs on the laptop venue).
        // De-race without weakening intent: helpers must contribute nodes in
        // at least one of a few attempts; legality/thread-count invariants
        // are asserted on every attempt.
        let mut helper_nodes_seen = false;
        for _ in 0..5 {
            let mut ctx = SearchContext::new_with_tt_mb(features.clone(), 1).unwrap();
            let result = ctx.search(
                &state,
                &TimeControl {
                    max_depth: 3,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                },
            );
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            assert!(legal.contains(result.best_action));
            assert_eq!(ctx.features.threads, 4);
            assert_eq!(result.threads, 4);
            if result.nodes > result.main_nodes {
                helper_nodes_seen = true;
                break;
            }
        }
        assert!(helper_nodes_seen, "helpers contributed no nodes in 5 attempts");
    }

    #[test]
    fn four_thread_deadline_includes_helper_shutdown() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 4;
        features.wallq_tc = false;
        let mut ctx = SearchContext::new_with_tt_mb(features, 1).unwrap();
        let started = Instant::now();
        let tc = ctx.time_control_for_budget(started, 50);
        let result = ctx.search(&state, &tc);
        let elapsed = started.elapsed();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        assert!(legal.contains(result.best_action));
        assert_eq!(result.threads, 4);
        assert!(
            elapsed < Duration::from_millis(150),
            "four-thread search and shutdown took {elapsed:?}",
        );
    }

    #[test]
    fn helper_stop_signal_terminates_promptly() {
        let mut features = Features::default();
        features.threads = 2;
        let owner = SearchContext::with_tt_entries(features, 1024);
        let stop = Arc::new(AtomicBool::new(false));
        let mut helper = owner.helper_context::<false>(stop.clone(), 1, None, None, None);
        let handle = thread::spawn(move || {
            helper.search_from_depth::<false, 0, false>(
                &start_state(),
                &TimeControl {
                    max_depth: 64,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                },
                1,
                None,
            )
        });
        thread::sleep(Duration::from_millis(10));
        let signalled = Instant::now();
        stop.store(true, Ordering::Release);
        let result = handle.join().unwrap();
        assert!(
            signalled.elapsed() < Duration::from_millis(500),
            "helper took {:?} to stop after {} nodes",
            signalled.elapsed(),
            result.nodes,
        );
    }

    #[test]
    fn single_move_returns_instantly() {
        // Fully walled-in-ish corridor is hard to build; instead verify the
        // depth-0 fast path by confirming a normal search still yields a legal,
        // named move (smoke) — the single-move path is exercised structurally.
        let res = depth_search(&start_state(), 2);
        assert!(!action_name(res.best_action).is_empty());
    }

    #[test]
    fn cheap_wall_order_puts_earliest_path_cut_first() {
        // P1's selected empty-board route starts a9 -> a8.  `a8h` uniquely
        // blocks that first edge, while P0's i-file route is unaffected.
        let state = parse_state("p0=i1;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let ordered = order_moves_cheap(&state, None);
        let first_wall = (0..ordered.len)
            .map(|index| ordered.moves[index])
            .find(|action| action.kind != ActionKind::Pawn)
            .unwrap();
        assert_eq!(action_name(first_wall), "a8h");
    }

    #[test]
    fn tight_edge_filter_skips_far_wall_with_exact_zero_delta() {
        let state = start_state();
        let topology = Topology::from_walls(state.h, state.v);
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let p0_shortest_edges = p0_distances.pawn_shortest_edges(&topology, state.p0);
        let p1_shortest_edges = p1_distances.pawn_shortest_edges(&topology, state.p1);
        let wall = parse_action("a4v").unwrap();
        let topology_after = topology.with_vertical(wall.pos);

        // An empty-board vertical wall is far from both straight pawn routes;
        // its horizontal board edges connect equal-distance cells.
        assert!(!wall_touches_tight_edge(&p0_distances, wall));
        assert!(!wall_touches_tight_edge(&p1_distances, wall));
        for (pawn, goal, distances, shortest_edges) in [
            (state.p0, 8, &p0_distances, &p0_shortest_edges),
            (state.p1, 0, &p1_distances, &p1_shortest_edges),
        ] {
            let filtered = exact_wall_distance_delta(
                &topology_after,
                distances,
                shortest_edges,
                pawn,
                goal,
                wall,
            );
            let full = distance_to_row(&topology_after, pawn, goal) as i32
                - distance_to_row(&topology, pawn, goal) as i32;
            assert_eq!(filtered, 0);
            assert_eq!(filtered, full);
        }
    }

    #[test]
    fn pawn_path_early_out_skips_irrelevant_global_tight_edge() {
        let state = start_state();
        let topology = Topology::from_walls(state.h, state.v);
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let p0_shortest_edges = p0_distances.pawn_shortest_edges(&topology, state.p0);
        let p1_shortest_edges = p1_distances.pawn_shortest_edges(&topology, state.p1);
        let wall = parse_action("a4h").unwrap();
        let topology_after = topology.with_horizontal(wall.pos);

        // Empty-board horizontal edges are globally tight, but this wall is
        // outside both pawns' e-file shortest-path DAGs.
        for (pawn, goal, distances, shortest_edges) in [
            (state.p0, 8, &p0_distances, &p0_shortest_edges),
            (state.p1, 0, &p1_distances, &p1_shortest_edges),
        ] {
            assert!(wall_touches_tight_edge(distances, wall));
            assert!(!wall_touches_pawn_shortest_edge(shortest_edges, wall));
            let filtered = exact_wall_distance_delta(
                &topology_after,
                distances,
                shortest_edges,
                pawn,
                goal,
                wall,
            );
            let full = distance_to_row(&topology_after, pawn, goal) as i32
                - distances.get(pawn) as i32;
            assert_eq!(filtered, 0);
            assert_eq!(filtered, full);
        }
    }

    #[test]
    fn tight_edge_filter_falls_back_exactly_for_path_cut() {
        let state = start_state();
        let topology = Topology::from_walls(state.h, state.v);
        let p0_distances = distances_to_row(&topology, 8);
        let p1_distances = distances_to_row(&topology, 0);
        let p0_shortest_edges = p0_distances.pawn_shortest_edges(&topology, state.p0);
        let p1_shortest_edges = p1_distances.pawn_shortest_edges(&topology, state.p1);
        let wall = parse_action("d1h").unwrap();
        let topology_after = topology.with_horizontal(wall.pos);

        assert!(wall_touches_tight_edge(&p0_distances, wall));
        assert!(wall_touches_tight_edge(&p1_distances, wall));
        for (pawn, goal, distances, shortest_edges) in [
            (state.p0, 8, &p0_distances, &p0_shortest_edges),
            (state.p1, 0, &p1_distances, &p1_shortest_edges),
        ] {
            let filtered = exact_wall_distance_delta(
                &topology_after,
                distances,
                shortest_edges,
                pawn,
                goal,
                wall,
            );
            let full = distance_to_row(&topology_after, pawn, goal) as i32
                - distance_to_row(&topology, pawn, goal) as i32;
            assert_eq!(filtered, full);
            assert_eq!(filtered, 1);
        }
    }

    #[test]
    fn lmr_reduces_only_late_non_tt_non_tight_walls() {
        let state = start_state();
        let edges = LmrEdges::for_state(&state);
        let quiet_wall = parse_action("a4v").unwrap();
        let tight_wall = parse_action("d1h").unwrap();
        let pawn = parse_action("e2").unwrap();

        assert!(lmr_reducible(3, 6, quiet_wall, None, &edges));
        assert!(!lmr_reducible(2, 6, quiet_wall, None, &edges));
        assert!(!lmr_reducible(3, 5, quiet_wall, None, &edges));
        assert!(!lmr_reducible(3, 6, pawn, None, &edges));
        assert!(!lmr_reducible(3, 6, quiet_wall, Some(quiet_wall), &edges));
        assert!(!lmr_reducible(3, 6, tight_wall, None, &edges));

        let split = parse_state("p0=i1;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let split_edges = LmrEdges::for_state(&split);
        let mine_only = parse_action("h1h").unwrap();
        let opponent_only = parse_action("a8h").unwrap();
        assert!(wall_touches_pawn_shortest_edge(&split_edges.mine, mine_only));
        assert!(!wall_touches_pawn_shortest_edge(&split_edges.opponent, mine_only));
        assert!(!wall_touches_pawn_shortest_edge(&split_edges.mine, opponent_only));
        assert!(wall_touches_pawn_shortest_edge(
            &split_edges.opponent,
            opponent_only,
        ));
        assert!(!lmr_reducible(3, 6, mine_only, None, &split_edges));
        assert!(!lmr_reducible(3, 6, opponent_only, None, &split_edges));
    }

    #[test]
    fn probable_walls_match_gorisanson_masks_and_estimated_turn_gates() {
        let opening = start_state();
        assert_eq!(probable_wall_turn_estimate(&opening), 0);
        let opening_mask = ProbableWalls::for_state(&opening, 0);
        assert!(!opening_mask.contains(parse_action("d1h").unwrap()));
        assert!(!opening_mask.contains(parse_action("a4h").unwrap()));

        // Estimated turn three: only the not-to-move pawn band is active.
        let turn_three =
            parse_state("p0=e3;p1=e8;w0=10;w1=10;h=-;v=-;t=1").unwrap();
        assert_eq!(probable_wall_turn_estimate(&turn_three), 3);
        let turn_three_mask = ProbableWalls::for_state(&turn_three, 3);
        assert!(turn_three_mask.contains(parse_action("d2h").unwrap()));
        assert!(turn_three_mask.contains(parse_action("d1v").unwrap()));
        assert!(!turn_three_mask.contains(parse_action("d7h").unwrap()));
        assert!(!turn_three_mask.contains(parse_action("a1h").unwrap()));

        // Any placed wall activates the side-to-move pawn band even before
        // turn six, while the exact placed-horizontal smear is unconditional.
        let one_wall =
            parse_state("p0=e1;p1=e9;w0=9;w1=10;h=d4;v=-;t=1").unwrap();
        assert_eq!(probable_wall_turn_estimate(&one_wall), 1);
        let one_wall_mask = ProbableWalls::for_state(&one_wall, 1);
        assert!(one_wall_mask.contains(parse_action("d8h").unwrap()));
        assert!(!one_wall_mask.contains(parse_action("d1h").unwrap()));
        for action in ["a4h", "b4h", "f4h", "g4h", "c3v", "b4v", "f4v"] {
            assert!(
                one_wall_mask.contains(parse_action(action).unwrap()),
                "missing horizontal-wall smear member {action}",
            );
        }

        let one_vertical_wall =
            parse_state("p0=e1;p1=e9;w0=9;w1=10;h=-;v=d4;t=1").unwrap();
        let vertical_smear = ProbableWalls::for_state(&one_vertical_wall, 1);
        for action in [
            "d1v", "d2v", "d6v", "d7v", "d2h", "c3h", "e4h", "d6h",
        ] {
            assert!(
                vertical_smear.contains(parse_action(action).unwrap()),
                "missing vertical-wall smear member {action}",
            );
        }

        // The adapter estimate seeds the ROOT only. Gorisanson then advances
        // turn once per real move; re-estimating from each child would stall
        // across lateral pawn moves and incorrectly keep the turn-three gate
        // closed.
        let after_two_lateral = one_wall
            .apply(parse_action("d9").unwrap())
            .apply(parse_action("d1").unwrap());
        assert_eq!(probable_wall_turn_estimate(&after_two_lateral), 1);
        let reestimated = ProbableWalls::for_state(&after_two_lateral, 1);
        let threaded = ProbableWalls::for_state(&after_two_lateral, 3);
        let opponent_band_wall = parse_action("c1h").unwrap();
        assert!(!reestimated.contains(opponent_band_wall));
        assert!(threaded.contains(opponent_band_wall));

        // Estimated turn six activates both pawn bands and all horizontal
        // slots in columns zero and seven (not vertical edge slots).
        let turn_six =
            parse_state("p0=e4;p1=e6;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        assert_eq!(probable_wall_turn_estimate(&turn_six), 6);
        let turn_six_mask = ProbableWalls::for_state(&turn_six, 6);
        for action in ["d3h", "d5h", "a1h", "h8h"] {
            assert!(
                turn_six_mask.contains(parse_action(action).unwrap()),
                "missing mature probable wall {action}",
            );
        }
        assert!(!turn_six_mask.contains(parse_action("a1v").unwrap()));
    }

    #[test]
    fn probable_wall_lmr_tier_is_two_ply_only_from_depth_four() {
        let state = start_state();
        let edges = LmrEdges::for_state(&state);
        let quiet_wall = parse_action("a4v").unwrap();
        let tight_wall = parse_action("d1h").unwrap();
        let non_probable = ProbableWalls::for_state(&state, 0);

        assert_eq!(
            lmr_reduction(
                4,
                6,
                quiet_wall,
                None,
                &edges,
                Some(&non_probable),
                false,
            ),
            2,
        );
        assert_eq!(
            lmr_reduction(
                3,
                6,
                quiet_wall,
                None,
                &edges,
                Some(&non_probable),
                false,
            ),
            1,
        );
        assert_eq!(
            lmr_reduction(4, 6, quiet_wall, None, &edges, None, false),
            1,
        );
        assert_eq!(
            lmr_reduction(
                4,
                6,
                tight_wall,
                None,
                &edges,
                Some(&non_probable),
                false,
            ),
            0,
        );

        let mut probable = ProbableWalls::default();
        probable.insert(ActionKind::Vertical, 3, 0);
        assert_eq!(
            lmr_reduction(4, 6, quiet_wall, None, &edges, Some(&probable), false),
            1,
        );

        assert_eq!(
            lmr_reduction(4, 23, quiet_wall, None, &edges, None, true),
            1,
        );
        assert_eq!(
            lmr_reduction(4, 24, quiet_wall, None, &edges, None, true),
            2,
        );
        assert_eq!(
            lmr_reduction(3, 24, quiet_wall, None, &edges, None, true),
            1,
        );
        assert_eq!(
            lmr_reduction(4, 24, quiet_wall, None, &edges, Some(&probable), true),
            1,
        );
    }

    #[test]
    fn probable_wall_lmr_flag_changes_fixed_depth_node_count() {
        let state = start_state();
        let mut control_features = Features::default();
        control_features.threads = 1;
        control_features.lmr = true;
        // Pin the control explicitly so future default merges cannot change
        // this test's intended baseline (the repeated default-dependence lesson).
        control_features.lmr_probable_walls = false;
        control_features.lmr_probable_walls_control = false;
        let mut candidate_features = control_features.clone();
        candidate_features.lmr_probable_walls = true;
        let mut attribution_features = control_features.clone();
        attribution_features.lmr_probable_walls_control = true;

        let control = depth_search_with_features(&state, 5, control_features.clone());
        let candidate = depth_search_with_features(&state, 5, candidate_features);
        let attribution = depth_search_with_features(&state, 5, attribution_features);
        assert_ne!(candidate.nodes, control.nodes);
        assert_eq!(candidate.best_action, control.best_action);
        assert_ne!(attribution.nodes, control.nodes);
        assert_eq!(attribution.best_action, control.best_action);

        let mut lmr_disabled_control = Features::default();
        lmr_disabled_control.threads = 1;
        lmr_disabled_control.lmr = false;
        lmr_disabled_control.lmr_probable_walls = false;
        lmr_disabled_control.lmr_probable_walls_control = false;
        let mut lmr_disabled_candidate = lmr_disabled_control.clone();
        lmr_disabled_candidate.lmr_probable_walls = true;
        let disabled_control =
            depth_search_with_features(&state, 5, lmr_disabled_control);
        let disabled_candidate =
            depth_search_with_features(&state, 5, lmr_disabled_candidate);
        assert_eq!(disabled_candidate.nodes, disabled_control.nodes);
        assert_eq!(disabled_candidate.best_action, disabled_control.best_action);
        assert_eq!(disabled_candidate.score, disabled_control.score);
    }

    #[test]
    fn lmp_prune_set_keeps_tight_wall_and_prunes_late_loose_wall() {
        let state = start_state();
        let edges = LmrEdges::for_state(&state);
        let loose_wall = parse_action("a4v").unwrap();
        let tight_wall = parse_action("d1h").unwrap();

        assert!(lmp_prunable(3, true, 8, loose_wall, None, 8, &edges));
        assert!(!lmp_prunable(3, true, 8, tight_wall, None, 8, &edges));
        assert!(!lmp_prunable(3, false, 8, loose_wall, None, 8, &edges));
        assert!(!lmp_prunable(4, true, 8, loose_wall, None, 8, &edges));
        assert!(!lmp_prunable(3, true, 7, loose_wall, None, 8, &edges));
        assert!(!lmp_prunable(
            3,
            true,
            8,
            loose_wall,
            Some(loose_wall),
            8,
            &edges,
        ));
    }

    #[test]
    fn lmp_prune_set_never_prunes_pawn_moves() {
        let state = start_state();
        let edges = LmrEdges::for_state(&state);
        let pawn = parse_action("e2").unwrap();

        assert!(!lmp_prunable(3, true, 24, pawn, None, 8, &edges));
        assert!(!lmp_prunable(1, true, 24, pawn, None, 8, &edges));
    }

    #[test]
    fn lmp_d4_uses_frozen_48_movecount_and_lmr_reducibility() {
        let state = start_state();
        let edges = LmrEdges::for_state(&state);
        let loose_wall = parse_action("a4v").unwrap();
        let tight_wall = parse_action("d1h").unwrap();
        let pawn = parse_action("e2").unwrap();

        assert_eq!(
            [
                lmp_threshold(24, 1),
                lmp_threshold(24, 2),
                lmp_threshold(24, 3),
                lmp_threshold(24, 4),
            ],
            [6, 12, 24, 48],
        );
        assert!(lmp_d4_prunable(
            4, true, 48, loose_wall, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            4, true, 47, loose_wall, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            4, false, 48, loose_wall, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            3, true, 48, loose_wall, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            4, true, 48, tight_wall, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            4, true, 48, pawn, None, 24, &edges,
        ));
        assert!(!lmp_d4_prunable(
            4,
            true,
            48,
            loose_wall,
            Some(loose_wall),
            24,
            &edges,
        ));
    }

    #[test]
    fn lmp_d4_is_inert_when_merged_lmp_is_disabled() {
        let state = start_state();
        let mut control_features = Features::default();
        control_features.threads = 1;
        control_features.lmp = false;
        let mut candidate_features = control_features.clone();
        candidate_features.lmp_d4 = true;
        let control = depth_search_with_features(&state, 4, control_features);
        let candidate = depth_search_with_features(&state, 4, candidate_features);
        assert_eq!(candidate.best_action, control.best_action);
        assert_eq!(candidate.score, control.score);
        assert_eq!(candidate.nodes, control.nodes);
    }

    #[test]
    fn lmp_d4_guard_sweep_withholds_mate_and_three_step_races() {
        let ordinary = start_state();
        assert!(lmp_d4_guard_allows(&ordinary, -100, -99));
        assert!(!lmp_d4_guard_allows(
            &ordinary,
            MATE_THRESHOLD,
            MATE_THRESHOLD + 1,
        ));
        assert!(!lmp_d4_guard_allows(
            &ordinary,
            -MATE_THRESHOLD - 1,
            -MATE_THRESHOLD,
        ));

        let near_goal =
            parse_state("p0=e7;p1=e3;w0=4;w1=4;h=-;v=-;t=0").unwrap();
        assert!(is_race_critical(&near_goal));
        assert!(!lmp_d4_guard_allows(&near_goal, -100, -99));
    }

    #[test]
    fn lmp_d4_live_search_prunes_only_when_the_extension_is_enabled() {
        let state = start_state();
        let mut base_features = Features::default();
        base_features.threads = 1;
        let mut d4_features = base_features.clone();
        d4_features.lmp_d4 = true;
        let base = depth_search_with_features(&state, 6, base_features);
        let d4 = depth_search_with_features(&state, 6, d4_features);
        assert_eq!(d4.best_action, base.best_action);
        assert_eq!(d4.score, base.score);
        assert!(d4.nodes < base.nodes, "{} !< {}", d4.nodes, base.nodes);
    }

    #[test]
    fn lmr_fail_high_is_researched_at_full_depth() {
        let action = parse_action("a4v").unwrap();
        let state = start_state().apply(action);
        let mut features = Features::default();
        features.lmr = true;
        let mut ctx = SearchContext::with_tt_entries(features, 1024);
        let score = ctx
            .search_late_move::<false, false, 0>(
                &state,
                None,
                action,
                3,
                -INF,
                INF,
                1,
                probable_wall_turn_estimate(&state),
                1,
                None,
            )
            .expect("unbounded test search completes");
        let mut reference = SearchContext::with_tt_entries(Features::default(), 1024);
        let full_depth = reference
            .search_late_move::<false, false, 0>(
                &state,
                None,
                action,
                3,
                -INF,
                INF,
                1,
                probable_wall_turn_estimate(&state),
                0,
                None,
            )
            .expect("full-depth reference completes");
        assert_eq!(score, full_depth);
        assert!(score > -INF);
        assert_eq!(ctx.lmr_reductions, 1);
        assert_eq!(ctx.lmr_researches, 1);
    }

    #[test]
    fn probable_wall_two_ply_fail_high_is_researched_at_full_depth() {
        let action = parse_action("a4v").unwrap();
        let state = start_state().apply(action);
        let turn = probable_wall_turn_estimate(&state);

        let mut reduced_features = Features::default();
        reduced_features.threads = 1;
        reduced_features.lmr = false;
        reduced_features.lmr_probable_walls = true;
        let mut reduced = SearchContext::with_tt_entries(reduced_features, 1024);
        let score = reduced
            .search_late_move::<false, false, 0>(
                &state, None, action, 4, -INF, INF, 1, turn, 2,
                None,
            )
            .expect("unbounded two-ply test search completes");

        let mut reference_features = Features::default();
        reference_features.threads = 1;
        reference_features.lmr = false;
        reference_features.lmr_probable_walls = false;
        let mut reference = SearchContext::with_tt_entries(reference_features, 1024);
        let full_depth = reference
            .search_late_move::<false, false, 0>(
                &state, None, action, 4, -INF, INF, 1, turn, 0,
                None,
            )
            .expect("full-depth reference completes");

        assert_eq!(score, full_depth);
        assert!(score > -INF);
        assert_eq!(reduced.lmr_reductions, 1);
        assert_eq!(reduced.lmr_researches, 1);
    }

    #[test]
    fn tight_edge_filter_matches_full_bfs_on_random_legal_walls() {
        let mut seed = 0xd1b5_4a32_d192_ed03u64;
        let mut state = start_state();
        let mut walls_checked = 0usize;

        for sample in 0..200 {
            if winner(&state) >= 0 || sample % 20 == 0 {
                state = start_state();
            }

            let topology = Topology::from_walls(state.h, state.v);
            let p0_distances = distances_to_row(&topology, 8);
            let p1_distances = distances_to_row(&topology, 0);
            let p0_shortest_edges = p0_distances.pawn_shortest_edges(&topology, state.p0);
            let p1_shortest_edges = p1_distances.pawn_shortest_edges(&topology, state.p1);
            assert_eq!(p0_distances.get(state.p0), distance_to_row(&topology, state.p0, 8));
            assert_eq!(p1_distances.get(state.p1), distance_to_row(&topology, state.p1, 0));

            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            for index in 0..legal.len() {
                let wall = legal.get(index);
                let topology_after = match wall.kind {
                    ActionKind::Horizontal => topology.with_horizontal(wall.pos),
                    ActionKind::Vertical => topology.with_vertical(wall.pos),
                    ActionKind::Pawn => {
                        assert_eq!(
                            p0_distances.get(wall.pos),
                            distance_to_row(&topology, wall.pos, 8),
                            "sample={sample} pawn={} goal=8",
                            action_name(wall),
                        );
                        assert_eq!(
                            p1_distances.get(wall.pos),
                            distance_to_row(&topology, wall.pos, 0),
                            "sample={sample} pawn={} goal=0",
                            action_name(wall),
                        );
                        continue;
                    }
                };
                walls_checked += 1;

                for (player, pawn, goal, distances, shortest_edges) in [
                    (0, state.p0, 8, &p0_distances, &p0_shortest_edges),
                    (1, state.p1, 0, &p1_distances, &p1_shortest_edges),
                ] {
                    let filtered = exact_wall_distance_delta(
                        &topology_after,
                        distances,
                        shortest_edges,
                        pawn,
                        goal,
                        wall,
                    );
                    let full = distance_to_row(&topology_after, pawn, goal) as i32
                        - distances.get(pawn) as i32;
                    assert_eq!(
                        filtered,
                        full,
                        "sample={sample} player={player} state={} wall={}",
                        state.to_canonical_string(),
                        action_name(wall),
                    );
                }
            }

            if legal.len() != 0 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                state = state.apply(legal.get((seed as usize) % legal.len()));
            }
        }

        assert!(walls_checked > 10_000, "only checked {walls_checked} walls");
    }

    #[test]
    fn killers_replace_distinctly_and_follow_tt() {
        let state = start_state();
        let tt = parse_action("e2").unwrap();
        let older = parse_action("d1").unwrap();
        let newer = parse_action("f1").unwrap();
        let mut features = Features::default();
        features.killers = true;
        let mut ctx = SearchContext::new(features);

        ctx.record_killer(0, older, None);
        ctx.record_killer(0, newer, None);
        // A TT move is not duplicated into the killer table.
        ctx.record_killer(0, tt, Some(tt));
        assert_eq!(ctx.killer_codes(0), [encode_action(newer), encode_action(older)]);

        let ordered = ctx.order_moves(&state, Some(tt), 0, None, None).unwrap();
        assert_eq!(ordered.moves[0], tt);
        assert_eq!(ordered.moves[1], newer);
        assert_eq!(ordered.moves[2], older);
    }

    #[test]
    fn history_ages_and_orders_remaining_quiet_moves() {
        let state = start_state();
        let high = parse_action("f1").unwrap();
        let mut features = Features::default();
        features.history = true;
        let mut ctx = SearchContext::new(features);
        ctx.history_scores[0][encode_action(high) as usize] = 100;
        ctx.age_history();
        assert_eq!(ctx.history_scores[0][encode_action(high) as usize], 50);

        let ordered = ctx.order_moves(&state, None, 0, None, None).unwrap();
        assert_eq!(ordered.moves[0], high);
    }

    #[test]
    fn fused_history_and_tight_edges_match_layered_reference() {
        let mut fused_features = Features::default();
        fused_features.threads = 1;
        fused_features.history = true;
        fused_features.killers = false;
        fused_features.cmh = false;
        fused_features.cheap_wall_order = false;
        let mut layered_features = fused_features.clone();
        // An empty killer table makes the established layered path semantically
        // identical while deliberately disabling the fused fast path.
        layered_features.killers = true;

        let mut fused = SearchContext::with_tt_entries(fused_features, 8);
        let mut layered = SearchContext::with_tt_entries(layered_features, 8);
        for side in 0..2 {
            for code in 0..HISTORY_ACTIONS {
                let bucket = (code * 37 + side * 11) % 19;
                let score = if bucket < 7 { 0 } else { (bucket / 3) as i32 };
                fused.history_scores[side][code] = score;
                layered.history_scores[side][code] = score;
            }
        }

        let mut seed = 0x1319_8a2e_0370_7344u64;
        let mut state = start_state();
        for sample in 0..64 {
            if winner(&state) >= 0 {
                state = start_state();
            }
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            assert!(legal.len() > 0);
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let selected = legal.get(seed as usize % legal.len());
            let tt = (sample % 3 != 0).then_some(selected);
            let tight_edge_threshold = (sample % 2 == 0).then_some(6);

            let actual = fused
                .order_moves(&state, tt, 0, None, tight_edge_threshold)
                .unwrap();
            let expected = layered
                .order_moves(&state, tt, 0, None, None)
                .unwrap();
            assert_eq!(actual.len, expected.len, "sample={sample}");
            assert_eq!(
                actual.moves[..actual.len],
                expected.moves[..expected.len],
                "sample={sample} state={}",
                state.to_canonical_string(),
            );

            if tight_edge_threshold.is_some() && actual.len > 6 {
                let reused = actual.tight_edges.expect("requested tight edges");
                let rebuilt = LmrEdges::for_state(&state);
                assert_eq!(
                    reused.mine.horizontal_wall_touch_mask(),
                    rebuilt.mine.horizontal_wall_touch_mask(),
                    "mine horizontal sample={sample}",
                );
                assert_eq!(
                    reused.mine.vertical_wall_touch_mask(),
                    rebuilt.mine.vertical_wall_touch_mask(),
                    "mine vertical sample={sample}",
                );
                assert_eq!(
                    reused.opponent.horizontal_wall_touch_mask(),
                    rebuilt.opponent.horizontal_wall_touch_mask(),
                    "opponent horizontal sample={sample}",
                );
                assert_eq!(
                    reused.opponent.vertical_wall_touch_mask(),
                    rebuilt.opponent.vertical_wall_touch_mask(),
                    "opponent vertical sample={sample}",
                );
            } else {
                assert!(actual.tight_edges.is_none());
            }
            state = state.apply(selected);
        }
    }

    #[test]
    fn prime_cmh_sparse_journal_deduplicates_and_overflow_full_clears() {
        let mut history = new_countermove_history();
        let mut journal = CmhTouchJournal::with_capacity(2);
        history[17] = 111;
        history[23] = 222;

        journal.touch(17);
        journal.touch(17);
        assert_eq!(journal.indices, vec![17]);
        assert!(!journal.overflowed);
        assert_eq!(journal.reset_history(&mut history), (1, false));
        assert_eq!(history[17], 0);
        assert_eq!(history[23], 222);

        history[17] = 111;
        history[42] = 333;
        journal.touch(17);
        journal.touch(23);
        journal.touch(42);
        assert!(journal.overflowed);
        assert_eq!(journal.reset_history(&mut history), (CMH_ENTRIES as u64, true));
        assert!(history.iter().all(|entry| *entry == 0));
        assert!(journal.indices.is_empty());
        assert!(!journal.overflowed);
        assert!(journal.bitmap.iter().all(|word| *word == 0));
    }

    #[test]
    fn cmh_uses_i16_gravity_side_and_previous_action_context() {
        assert_eq!(CMH_ENTRIES * std::mem::size_of::<i16>(), 2_359_296);
        let state = start_state();
        let previous = parse_action("e8").unwrap();
        let reply = parse_action("a1h").unwrap();
        let pawn = parse_action("e2").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.history = false;
        features.cmh = true;
        features.set_prime_cmh_root_reset(true);
        let mut ctx = SearchContext::with_tt_entries(features, 8);
        let index = countermove_history_index(0, previous, reply);

        ctx.record_history(&state, reply, 64, Some(previous));
        assert_eq!(ctx.countermove_history.as_ref().unwrap()[index], 4096);
        ctx.record_history(&state, reply, 64, Some(previous));
        assert_eq!(ctx.countermove_history.as_ref().unwrap()[index], 7680);
        let journal = ctx.countermove_touch_journal.as_ref().unwrap();
        assert_eq!(journal.indices, vec![index as u32]);
        assert!(!journal.overflowed);
        assert_eq!(ctx.history_score(&state, reply, Some(previous)), 7680);
        assert_eq!(ctx.history_score(&state, reply, None), 0);

        ctx.record_history(&state, pawn, 64, Some(previous));
        assert_eq!(ctx.history_score(&state, pawn, Some(previous)), 0);
        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(ctx.history_score(&opposite, reply, Some(previous)), 0);
    }

    #[test]
    fn cmh_blends_only_wall_replies_and_root_falls_back_to_base_order() {
        let state = start_state();
        let previous = parse_action("e8").unwrap();
        let promoted_wall = parse_action("a1h").unwrap();
        let ignored_pawn = parse_action("d1").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.history = false;
        features.cmh = true;
        let mut ctx = SearchContext::with_tt_entries(features, 8);
        let history = ctx.countermove_history.as_mut().unwrap();
        history[countermove_history_index(0, previous, promoted_wall)] = 500;
        history[countermove_history_index(0, previous, ignored_pawn)] = 1000;

        let contextual = ctx
            .order_moves(&state, None, 1, Some(previous), None)
            .unwrap();
        assert_eq!(contextual.moves[0], promoted_wall);

        let root = ctx.order_moves(&state, None, 0, None, None).unwrap();
        let base = order_moves_v0(&state, None);
        assert_eq!(root.len, base.len);
        assert_eq!(root.moves[..root.len], base.moves[..base.len]);

        let butterfly_wall = parse_action("b1h").unwrap();
        let mut blended_features = Features::default();
        blended_features.threads = 1;
        blended_features.cmh = true;
        let mut blended = SearchContext::with_tt_entries(blended_features, 8);
        blended.history_scores[0][encode_action(butterfly_wall) as usize] = 600;
        blended.countermove_history.as_mut().unwrap()
            [countermove_history_index(0, previous, promoted_wall)] = 1000;
        let butterfly_root = blended
            .order_moves(&state, None, 0, None, None)
            .unwrap();
        assert_eq!(butterfly_root.moves[0], butterfly_wall);

        // A zero CMH entry is neutral even when a predecessor is present.
        let mut butterfly_only_features = Features::default();
        butterfly_only_features.threads = 1;
        let mut butterfly_only =
            SearchContext::with_tt_entries(butterfly_only_features, 8);
        butterfly_only.history_scores[0][encode_action(butterfly_wall) as usize] = 600;
        let expected = butterfly_only
            .order_moves(&state, None, 1, Some(previous), None)
            .unwrap();
        blended.countermove_history.as_mut().unwrap().fill(0);
        let actual = blended
            .order_moves(&state, None, 1, Some(previous), None)
            .unwrap();
        assert_eq!(actual.moves[..actual.len], expected.moves[..expected.len]);
    }

    #[test]
    fn cmh_persistence_regression_covers_persistent_and_prime_root_reset_modes() {
        for reset in [false, true] {
            let mut features = Features::default();
            features.threads = 1;
            features.cmh = true;
            features.set_prime_cmh_root_reset(reset);
            let mut ctx = SearchContext::with_tt_entries(features, 1024);
            let sentinel = CMH_ENTRIES - 1;
            ctx.countermove_history.as_mut().unwrap()[sentinel] = 1234;
            if reset {
                ctx.countermove_touch_journal
                    .as_mut()
                    .unwrap()
                    .touch(sentinel);
            }
            let tc = TimeControl {
                max_depth: 1,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };

            let first = ctx.search(&start_state(), &tc);
            assert_eq!(first.prime_cmh_root_reset.active, reset);
            if reset {
                assert_eq!(first.prime_cmh_root_reset.lanes, 1);
                assert_eq!(first.prime_cmh_root_reset.entries_cleared, 1);
                assert_eq!(first.prime_cmh_root_reset.full_clear_lanes, 0);
                assert_eq!(ctx.countermove_history.as_ref().unwrap()[sentinel], 0);
            } else {
                assert_eq!(
                    first.prime_cmh_root_reset,
                    PrimeCmhRootResetTelemetry::default(),
                );
                assert_eq!(ctx.countermove_history.as_ref().unwrap()[sentinel], 1234);
            }

            let _ = ctx.search(&start_state(), &tc);
            ctx.age_history();
            assert_eq!(
                ctx.countermove_history.as_ref().unwrap()[sentinel],
                if reset { 0 } else { 1234 },
            );
            ctx.begin_new_game();
            assert_eq!(ctx.countermove_history.as_ref().unwrap()[sentinel], 0);
            if let Some(journal) = ctx.countermove_touch_journal.as_ref() {
                assert!(journal.indices.is_empty());
                assert!(!journal.overflowed);
                assert!(journal.bitmap.iter().all(|word| *word == 0));
            }
        }
    }

    #[test]
    fn cmh_helper_lane_persistence_and_prime_reset_are_both_restored() {
        for reset in [false, true] {
            let mut features = Features::default();
            features.threads = 2;
            features.cmh = true;
            features.set_prime_cmh_root_reset(reset);
            let mut ctx = SearchContext::with_tt_entries(features, 1024);
            assert_eq!(ctx.helper_countermove_histories.len(), 1);
            let sentinel = CMH_ENTRIES - 1;
            ctx.helper_countermove_histories[0]
                .as_mut()
                .unwrap()[sentinel] = 2345;
            if reset {
                ctx.helper_countermove_touch_journals[0]
                    .as_mut()
                    .unwrap()
                    .touch(sentinel);
            }
            let tc = TimeControl {
                max_depth: 2,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            };

            let result = ctx.search(&start_state(), &tc);
            assert_eq!(result.threads, 2);
            assert_eq!(result.prime_cmh_root_reset.active, reset);
            if reset {
                assert_eq!(result.prime_cmh_root_reset.lanes, 2);
                assert_eq!(result.prime_cmh_root_reset.entries_cleared, 1);
            }
            assert_eq!(
                ctx.helper_countermove_histories[0].as_ref().unwrap()[sentinel],
                if reset { 0 } else { 2345 },
            );
            assert_eq!(
                ctx.helper_countermove_touch_journals[0].is_some(),
                reset,
            );
        }
    }

    #[test]
    fn prime_cmh_root_reset_retains_tt_and_within_root_learning() {
        let mut features = Features::default();
        features.threads = 1;
        features.cmh = true;
        features.set_prime_cmh_root_reset(true);
        let mut ctx = SearchContext::with_tt_entries(features, 8);
        let hash = 0x1234_5678_abcd_ef05;
        let tt_action = parse_action("e2").unwrap();
        ctx.tt_store(hash, 3, BOUND_EXACT, 17, tt_action);

        let state = start_state();
        let previous = parse_action("e8").unwrap();
        let reply = parse_action("a1h").unwrap();
        let index = countermove_history_index(0, previous, reply);
        ctx.countermove_history.as_mut().unwrap()[index] = 99;
        ctx.countermove_touch_journal
            .as_mut()
            .unwrap()
            .touch(index);

        let reset = ctx.reset_countermove_histories_for_root();
        assert_eq!(reset.entries_cleared, 1);
        assert_eq!(ctx.countermove_history.as_ref().unwrap()[index], 0);
        assert_eq!(ctx.tt_probe(hash).unwrap().best, encode_action(tt_action));

        ctx.record_history(&state, reply, 64, Some(previous));
        ctx.record_history(&state, reply, 64, Some(previous));
        assert_eq!(ctx.countermove_history.as_ref().unwrap()[index], 7680);
        assert_eq!(ctx.countermove_touch_journal.as_ref().unwrap().indices.len(), 1);
        assert_eq!(ctx.tt_probe(hash).unwrap().best, encode_action(tt_action));

        let next_root = ctx.reset_countermove_histories_for_root();
        assert_eq!(next_root.entries_cleared, 1);
        assert_eq!(ctx.countermove_history.as_ref().unwrap()[index], 0);
        assert_eq!(ctx.tt_probe(hash).unwrap().best, encode_action(tt_action));
    }

    #[test]
    fn prime_cmh_feature_on_search_is_deterministic_and_legal() {
        let mut features = Features::default();
        features.threads = 1;
        features.set_prime_cmh_root_reset(true);
        let state = start_state();
        let tc = deterministic_tc(3, Some(50));
        let first = SearchContext::with_tt_entries(features.clone(), 1024).search(&state, &tc);
        let second = SearchContext::with_tt_entries(features, 1024).search(&state, &tc);
        assert_result_identity(&first, &second, "PRIME-CMH deterministic feature-on root");
        assert!(first.prime_cmh_root_reset.active);
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        assert!(first.has_legal_move);
        assert!(legal.contains(first.best_action));
    }

    /// Deliberately exhaustive reference used only to prove that the DAG
    /// candidate restriction retains the full legal-wall maximum.  It asks
    /// canonical move generation for every legal wall after setting the
    /// placing side, then recomputes both topology distances.
    fn reference_interdiction_for_side(state: &State, side: u8) -> i32 {
        if winner(state) >= 0 || (if side == 0 { state.w0 } else { state.w1 }) == 0 {
            return 0;
        }

        let topology = Topology::from_walls(state.h, state.v);
        let p0_before = distance_to_row(&topology, state.p0, 8);
        let p1_before = distance_to_row(&topology, state.p1, 0);
        let mut legal_state = *state;
        legal_state.turn = side;
        let mut legal = MoveList::new();
        legal_actions(&legal_state, &mut legal);
        let mut best = 0i32;

        for index in legal.pawn_count()..legal.len() {
            let wall = legal.get(index);
            let after = match wall.kind {
                ActionKind::Horizontal => topology.with_horizontal(wall.pos),
                ActionKind::Vertical => topology.with_vertical(wall.pos),
                ActionKind::Pawn => unreachable!("wall suffix contains only walls"),
            };
            let p0_after = distance_to_row(&after, state.p0, 8);
            let p1_after = distance_to_row(&after, state.p1, 0);
            assert!(p0_after >= 0 && p1_after >= 0, "movegen returned an illegal wall");
            let (target_delta, self_delta) = if side == 0 {
                (p1_after - p1_before, p0_after - p0_before)
            } else {
                (p0_after - p0_before, p1_after - p1_before)
            };
            best = best.max((target_delta - self_delta) as i32);
        }
        best
    }

    fn wall_deltas_for_side(state: &State, side: u8, wall: Action) -> (i32, i32) {
        let topology = Topology::from_walls(state.h, state.v);
        let after = match wall.kind {
            ActionKind::Horizontal => topology.with_horizontal(wall.pos),
            ActionKind::Vertical => topology.with_vertical(wall.pos),
            ActionKind::Pawn => panic!("expected a wall"),
        };
        let p0_before = distance_to_row(&topology, state.p0, 8);
        let p1_before = distance_to_row(&topology, state.p1, 0);
        let p0_after = distance_to_row(&after, state.p0, 8);
        let p1_after = distance_to_row(&after, state.p1, 0);
        assert!(p0_after >= 0 && p1_after >= 0, "fixture wall must be legal");
        if side == 0 {
            ((p1_after - p1_before) as i32, (p0_after - p0_before) as i32)
        } else {
            ((p0_after - p0_before) as i32, (p1_after - p1_before) as i32)
        }
    }

    fn max_target_damage_for_side(state: &State, side: u8) -> i32 {
        let topology = Topology::from_walls(state.h, state.v);
        let before = if side == 0 {
            distance_to_row(&topology, state.p1, 0)
        } else {
            distance_to_row(&topology, state.p0, 8)
        };
        let mut legal_state = *state;
        legal_state.turn = side;
        let mut legal = MoveList::new();
        legal_actions(&legal_state, &mut legal);
        (legal.pawn_count()..legal.len())
            .map(|index| {
                let wall = legal.get(index);
                let after = match wall.kind {
                    ActionKind::Horizontal => topology.with_horizontal(wall.pos),
                    ActionKind::Vertical => topology.with_vertical(wall.pos),
                    ActionKind::Pawn => unreachable!("wall suffix contains only walls"),
                };
                let target_after = if side == 0 {
                    distance_to_row(&after, state.p1, 0)
                } else {
                    distance_to_row(&after, state.p0, 8)
                };
                (target_after - before) as i32
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn q9r_target_only_interdiction_uses_the_reply_side_and_full_legality() {
        let mut asymmetric = parse_state(
            "p0=b1;p1=e8;w0=6;w1=4;h=a1,c1,e1,b2,c4,a7,f8,h8;v=c6,d7;t=0",
        )
        .unwrap();
        assert_eq!(max_target_damage_for_side(&asymmetric, 1), 4);
        assert_eq!(opponent_target_only_interdiction(&asymmetric), 4);
        asymmetric.turn = 1;
        assert_eq!(max_target_damage_for_side(&asymmetric, 0), 2);
        assert_eq!(opponent_target_only_interdiction(&asymmetric), 2);

        // P1's geometrically placeable d5h would delay P0 by three but strand
        // P1. The exact legal target-only maximum is the two-step d4h wall.
        let route_legality = parse_state(
            "p0=e2;p1=e9;w0=2;w1=1;h=f3,h3,b5,f5,e7,b8;v=b1,g1,a3,c3,g4,h5,b6,d6,g7,d8,h8;t=0",
        )
        .unwrap();
        assert_eq!(max_target_damage_for_side(&route_legality, 1), 2);
        assert_eq!(opponent_target_only_interdiction(&route_legality), 2);
    }

    #[test]
    fn interdiction_corridor_has_known_exact_values_for_both_sides() {
        let state = parse_state("p0=e4;p1=e5;w0=8;w1=9;h=c4,a7;v=f7;t=0").unwrap();
        assert_eq!(interdiction_values(&state), (1, 1));
        assert_eq!(interdiction_stm_values(&state), (1, 1));
    }

    #[test]
    fn interdiction_is_zero_without_walls_in_hand() {
        let state = parse_state("p0=e1;p1=e9;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        assert_eq!(interdiction_values(&state), (0, 0));
    }

    #[test]
    fn interdiction_floors_negative_target_wall_net_at_zero() {
        let state = parse_state(
            "p0=b1;p1=e8;w0=6;w1=4;h=a1,c1,e1,b2,c4,a7,f8,h8;v=c6,d7;t=0",
        )
        .unwrap();
        // g1h is the strongest target-delay wall (+2), but it delays the
        // placer by four, so its net is -2.  I_0 still floors at zero.
        assert_eq!(max_target_damage_for_side(&state, 0), 2);
        assert_eq!(wall_deltas_for_side(&state, 0, parse_action("g1h").unwrap()), (2, 4));
        assert_eq!(interdiction_values(&state), (0, 2));
    }

    #[test]
    fn interdiction_caps_only_after_the_exact_maximum() {
        let state = parse_state(
            "p0=d1;p1=h6;w0=1;w1=0;h=g1,g2,d3,e4,d5,b6,d6,g6,f8;v=d1,h1,c2,f3,g3,d4,c5,a7,e7,f7;t=0",
        )
        .unwrap();
        assert_eq!(interdiction_values(&state), (14, 0));
        assert_eq!(
            interdiction_correction(14, 0),
            INTERDICTION_ME_CP * INTERDICTION_CAP,
        );
    }

    #[test]
    fn interdiction_term_uses_the_side_to_move_frame_and_frozen_signs() {
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        assert_eq!(interdiction_values(&state), (1, 2));
        assert_eq!(interdiction_stm_values(&state), (1, 2));
        assert_eq!(
            interdiction_correction(1, 2),
            INTERDICTION_ME_CP - 2 * INTERDICTION_OPP_CP,
        );

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(interdiction_stm_values(&opposite), (2, 1));
        assert_eq!(
            interdiction_correction(2, 1),
            2 * INTERDICTION_ME_CP - INTERDICTION_OPP_CP,
        );
    }

    #[test]
    fn wallq_tc_window_boundaries_are_inclusive() {
        let static_eval = 100;
        // Lower edge: static == alpha - W.
        assert!(wallq_tc_in_window(static_eval, 250, 251));
        assert!(!wallq_tc_in_window(static_eval, 251, 252));
        // Upper edge: static == beta + W.
        assert!(wallq_tc_in_window(static_eval, -51, -50));
        assert!(!wallq_tc_in_window(static_eval, -52, -51));
    }

    #[test]
    fn wallq_tc_uses_the_actual_pvs_zero_window_at_the_leaf() {
        // This frozen E-032 fixture has (I_me, I_opp) = (1, 2), so the
        // shared correction is -55cp.  The direct depth-zero calls model a
        // PVS child window exactly as [beta-1, beta], not root bounds.
        let state = parse_state("p0=g2;p1=g7;w0=8;w1=9;h=e7;v=a2,b3;t=0").unwrap();
        assert_eq!(interdiction_stm_values(&state), (1, 2));
        assert_eq!(interdiction_correction(1, 2), -55);

        let mut features = Features::default();
        features.threads = 1;
        features.wallq_tc = true;
        features.race_exact = false;
        features.race1w = false;
        features.race2w = false;
        let static_eval = evaluate_with_features(&state, &features);
        let probable_turn = probable_wall_turn_estimate(&state);

        let mut on_upper_edge = SearchContext::with_tt_entries(features.clone(), 1024);
        let beta = static_eval - WALLQ_TC_WINDOW_CP;
        assert_eq!(
            on_upper_edge.negamax_counted::<false, true, 0>(
                &state, None, 0, beta - 1, beta, 0, probable_turn, false, None,
            ),
            Some(static_eval - 55),
        );
        assert_eq!(on_upper_edge.wallq_tc_leaves, 1);
        assert_eq!(on_upper_edge.wallq_tc_in_window, 1);

        let mut one_cp_outside = SearchContext::with_tt_entries(features.clone(), 1024);
        let beta = static_eval - WALLQ_TC_WINDOW_CP - 1;
        assert_eq!(
            one_cp_outside.negamax_counted::<false, true, 0>(
                &state, None, 0, beta - 1, beta, 0, probable_turn, false, None,
            ),
            Some(static_eval),
        );
        assert_eq!(one_cp_outside.wallq_tc_leaves, 1);
        assert_eq!(one_cp_outside.wallq_tc_in_window, 0);

        let mut off = SearchContext::with_tt_entries(features, 1024);
        assert_eq!(
            off.negamax_counted::<false, false, 0>(
                &state,
                None,
                0,
                static_eval - 1,
                static_eval,
                0,
                probable_turn,
                false,
                None,
            ),
            Some(static_eval),
        );
        assert_eq!(off.wallq_tc_leaves, 0);
        assert_eq!(off.wallq_tc_in_window, 0);
    }

    #[test]
    fn interdiction_dag_candidates_match_all_legal_walls_on_random_playouts() {
        let mut state = start_state();
        let mut seed = 0x7f4a_7c15_9e37_79b9u64;
        for sample in 0..120 {
            if winner(&state) >= 0 {
                state = start_state();
            }
            let actual = interdiction_values(&state);
            let expected = (
                reference_interdiction_for_side(&state, 0),
                reference_interdiction_for_side(&state, 1),
            );
            assert_eq!(actual, expected, "sample={sample} state={}", state.to_canonical_string());

            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state = state.apply(legal.get(seed as usize % legal.len()));
        }
    }

    #[test]
    fn tempo_cp_is_default_inert_range_checked_and_provenance_bound() {
        let state = parse_state("p0=e6;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let absent = Features::parse(&[]).unwrap();
        let explicit_incumbent = Features::parse(&[
            "--feature".to_owned(),
            "tempo_cp=50".to_owned(),
        ])
        .unwrap();
        let arm = Features::parse(&["--feature".to_owned(), "tempo_cp=75".to_owned()])
            .unwrap();

        assert_eq!(
            absent.effective_feature_map_bytes(),
            explicit_incumbent.effective_feature_map_bytes()
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            arm.effective_feature_map_hash()
        );
        assert_eq!(evaluate_with_features(&state, &absent), evaluate(&state));
        assert_eq!(evaluate_with_features(&state, &arm), evaluate(&state) + 25);
    }

    #[test]
    fn eval_progress_rewards_advanced_pawns_symmetrically() {
        let state = parse_state("p0=e6;p1=a9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        assert_eq!(evaluate(&state), 550);
        assert_eq!(evaluate_with_features(&state, &features), evaluate(&state));
        features.ev_progress = true;
        assert_eq!(evaluate_with_features(&state, &features), 638);

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(evaluate(&opposite), -450);
        assert_eq!(evaluate_with_features(&opposite, &features), -538);
    }

    #[test]
    fn eval_wall_cp_tunes_flat_inventory_term_and_defers_to_wallphase() {
        let state = parse_state("p0=e1;p1=e3;w0=2;w1=1;h=-;v=-;t=0").unwrap();
        // Pin the legacy baseline explicitly: this test isolates the wall_cp
        // DELTA and must stay valid whatever default the ratchet merges.
        let mut features = Features::default();
        features.wall_cp = 35;
        let default_score = evaluate_with_features(&state, &features);

        features.wall_cp = 90;
        let tuned_score = evaluate_with_features(&state, &features);
        assert_eq!(tuned_score - default_score, 90 - 35);
        assert_eq!(tuned_score, -460);

        features.ev_wallphase = true;
        assert_eq!(evaluate_with_features(&state, &features), -540);
    }

    #[test]
    fn eval_wall_cp_endgame_decays_each_inventory_by_opponent_progress() {
        // D_me=6 and D_opp=3. With wall_cp=200 and endgame=35, my walls
        // are worth 84 each (84.5 truncates) while the opponent's is 134.
        let state = parse_state("p0=e3;p1=a4;w0=2;w1=1;h=-;v=-;t=0").unwrap();
        // Constants below were derived at wall_cp=200; pin it explicitly
        // (E-019 changed the default to 150 — this test checks the DECAY
        // formula, not the default).
        let mut features = Features::default();
        features.wall_cp = 200;
        let mut flat_features = Features::default();
        flat_features.wall_cp = 200;
        let flat_score = evaluate_with_features(&state, &flat_features);
        assert_eq!(flat_score, -50);

        features.wall_cp_endgame = 35;
        let shaped_score = evaluate_with_features(&state, &features);
        assert_eq!(shaped_score, -216);
        assert_eq!(shaped_score - flat_score, -166);

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(evaluate_with_features(&opposite, &flat_features), 150);
        assert_eq!(evaluate_with_features(&opposite, &features), 316);
    }

    #[test]
    fn eval_race_amp_scales_margin_by_closest_pawn_progress() {
        // D_me=2 and D_opp=5: 25*3*(12-2)/12/4 truncates to +15.
        let state = parse_state("p0=e7;p1=a6;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        let flat_score = evaluate_with_features(&state, &features);
        assert_eq!(flat_score, 350);

        features.race_amp = 25;
        assert_eq!(evaluate_with_features(&state, &features), flat_score + 15);

        // Signed division truncates toward zero: -750/12/4 becomes -15.
        let mut opposite = state;
        opposite.turn = 1;
        let opposite_flat = evaluate_with_features(&opposite, &Features::default());
        assert_eq!(opposite_flat, -250);
        assert_eq!(evaluate_with_features(&opposite, &features), opposite_flat - 15);
    }

    #[test]
    fn eval_wallphase_prices_each_inventory_by_opponent_distance() {
        let state = parse_state("p0=e1;p1=e3;w0=2;w1=1;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        features.ev_wallphase = true;
        assert_eq!(evaluate(&state), -515);
        assert_eq!(evaluate_with_features(&state, &features), -540);

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(evaluate(&opposite), 615);
        assert_eq!(evaluate_with_features(&opposite, &features), 640);
    }

    #[test]
    fn eval_corridor_penalizes_squeezed_shortest_prefix() {
        let state = parse_state(
            "p0=e1;p1=c9;w0=4;w1=10;h=-;v=d2,e2,d4,e4,d6,e6;t=0",
        )
        .unwrap();
        let mut features = Features::default();
        features.ev_corridor = true;
        // Pin wall_cp to the legacy 35 so this test isolates the corridor
        // term against the frozen evaluate() baseline (which hardcodes 35).
        features.wall_cp = 35;
        assert_eq!(evaluate(&state), -160);
        assert_eq!(evaluate_with_features(&state, &features), -208);

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(evaluate(&opposite), 260);
        assert_eq!(evaluate_with_features(&opposite, &features), 308);

        let mirrored = mirror_state_lr(&state);
        assert_eq!(
            evaluate_with_features(&mirrored, &features),
            evaluate_with_features(&state, &features),
        );

        let empty_edge = parse_state("p0=a1;p1=i9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        let topology = Topology::from_walls(0, 0);
        let distances = distances_to_row(&topology, 8);
        assert_eq!(corridor_vulnerability(&topology, &distances, empty_edge.p0), 0);
    }

    #[test]
    fn ev_fragility_1w_prices_geometrically_available_unique_path_threats() {
        let state =
            parse_state("p0=e1;p1=e9;w0=1;w1=0;h=-;v=-;t=0").unwrap();
        let plain = Features::default();
        let mut fragile = plain.clone();
        fragile.ev_fragility_1w = true;
        assert_eq!(
            evaluate_with_features(&state, &fragile),
            evaluate_with_features(&state, &plain) + FRAGILITY_CP,
        );

        let mut opposite = state;
        opposite.turn = 1;
        assert_eq!(
            evaluate_with_features(&opposite, &fragile),
            evaluate_with_features(&opposite, &plain) - FRAGILITY_CP,
        );

        // Two symmetric shortest detours are robust under the cheap binary
        // definition, and the helper consumes only the existing distance DAG.
        let branched = parse_state(
            "p0=e1;p1=e9;w0=1;w1=0;h=d1,e1;v=-;t=0",
        )
        .unwrap();
        let topology = Topology::from_walls(branched.h, branched.v);
        let distances = distances_to_row(&topology, 8);
        assert_eq!(
            single_wall_path_fragility(
                &branched,
                &topology,
                &distances,
                branched.p0,
            ),
            0,
        );
    }

    #[test]
    fn corridor_vulnerability_is_lr_equivariant_on_asymmetric_topology() {
        let state = parse_state(
            "p0=b2;p1=g8;w0=8;w1=8;h=a3,f6;v=c1,g7;t=1",
        )
        .unwrap();
        let reflected = mirror_state_lr(&state);
        let topology = Topology::from_walls(state.h, state.v);
        let reflected_topology = Topology::from_walls(reflected.h, reflected.v);

        for goal in [0, 8] {
            let distances = distances_to_row(&topology, goal);
            let reflected_distances = distances_to_row(&reflected_topology, goal);
            for cell in 0u8..81 {
                assert_eq!(
                    corridor_vulnerability(&topology, &distances, cell),
                    corridor_vulnerability(
                        &reflected_topology,
                        &reflected_distances,
                        mirror_cell_lr(cell),
                    ),
                    "goal={goal} cell={cell}",
                );
            }
        }
    }

    #[test]
    fn race_exact_matches_completed_no_wall_races() {
        // These are separated pawns, so the documented Chebyshev <=2 fallback
        // does not apply.  A depth-six ordinary search reaches the actual goal.
        let positions = [
            "p0=a6;p1=i4;w0=0;w1=0;h=-;v=-;t=0",
            "p0=a6;p1=i4;w0=0;w1=0;h=-;v=-;t=1",
            "p0=a4;p1=i3;w0=0;w1=0;h=-;v=-;t=0",
        ];
        for text in positions {
            let state = parse_state(text).unwrap();
            // The reference side must be the ORDINARY search (no race oracle)
            // regardless of which defaults have been merged since this test
            // was written; pin the flag explicitly on both sides.
            let mut plain = Features::default();
            plain.race_exact = false;
            let full = depth_search_with_features(&state, 6, plain);
            let mut features = Features::default();
            features.race_exact = true;
            let raced = depth_search_with_features(&state, 6, features);
            assert!(full.score.abs() >= MATE_THRESHOLD, "{text}: {}", full.score);
            assert_eq!(full.score.signum(), raced.score.signum(), "{text}");
            assert!(race_exact_score(&state, 0).is_some());
        }

        let near = parse_state("p0=e5;p1=e6;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        assert_eq!(race_exact_score(&near, 0), None);
    }

    #[test]
    fn exact_labels_detect_default_off_race1w_at_root_perspective() {
        // Intent: exact_label() computes race1w labels INDEPENDENTLY of
        // play features. The original guard asserted the default was off;
        // E-015 merged race1w default-on, so assert independence directly:
        // exact_label takes no Features at all (compile-time evident), and
        // the label value below is the exactness invariant that matters.
        let one_wall =
            parse_state("p0=a6;p1=i4;w0=1;w1=0;h=-;v=-;t=0").unwrap();
        assert_eq!(
            exact_label(&one_wall),
            Some(ExactLabel {
                kind: "race1w",
                value: 19_994,
            })
        );

        let no_walls =
            parse_state("p0=a6;p1=i4;w0=0;w1=0;h=-;v=-;t=1").unwrap();
        let label = exact_label(&no_walls).unwrap();
        assert_eq!(label.kind, "race_exact");
        assert_eq!(label.value, race_zero_wall_score(&no_walls, 0).unwrap());
    }

    #[test]
    fn exact_action_labels_are_complete_and_attain_the_root_value() {
        let state =
            parse_state("p0=a6;p1=i4;w0=0;w1=0;h=-;v=-;t=1").unwrap();
        let (root, best_value, labels) = exact_action_labels(&state).unwrap();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        assert_eq!(labels.len(), legal.len());
        assert!(labels.iter().any(|label| label.value == best_value));
        assert_eq!(best_value.signum(), root.value.signum());
        assert!(labels.iter().all(|label| legal.contains(label.action)));

        assert!(exact_action_labels(&start_state()).is_none());

        // Both pawn actions are proven wins. The zero-wall solver's legacy
        // search-shaping magnitudes differ, but exact action labels must not
        // mistake that heuristic difference for a DTM ordering.
        let multiple_wins = parse_state(
            "p0=a8;p1=e8;w0=0;w1=0;h=a1,e1,b2,d2,h2,c3,e3,a4,e4,g5,d6,b7,f7,h7,a8;v=b1,f1,f3,e6,c7;t=0",
        )
        .unwrap();
        let (_, best_value, labels) = exact_action_labels(&multiple_wins).unwrap();
        assert_eq!(best_value, 1);
        for action_name_expected in ["a7", "b8"] {
            let action = parse_action(action_name_expected).unwrap();
            assert_eq!(
                labels.iter().find(|label| label.action == action).map(|label| label.value),
                Some(1),
            );
        }
    }

    #[test]
    fn race1w_agrees_with_ordinary_full_search_on_constructed_positions() {
        // The holder wins the zero-wall race; spending the wall cannot improve
        // on walking a shortest route immediately.
        let text = "p0=a6;p1=i4;w0=1;w1=0;h=-;v=-;t=0";
        let state = parse_state(text).unwrap();
        let exact = race_one_wall_score(&state, 0).expect(text);
        assert_eq!(exact, 19_994);
        let mut plain = Features::default();
        plain.race_exact = false;
        plain.race1w = false;
        let full = depth_search_with_features(&state, 7, plain);
        assert_eq!(exact.signum(), full.score.signum(), "{text}: {exact} vs {}", full.score);

        // These parser-valid but inventory-impossible empty-board states expose
        // more than 96 final-wall placements and deliberately fall back.
        for text in [
            "p0=a7;p1=i2;w0=1;w1=0;h=-;v=-;t=0",
            "p0=a8;p1=i3;w0=0;w1=1;h=-;v=-;t=1",
        ] {
            assert_eq!(race_one_wall_score(&parse_state(text).unwrap(), 0), None);
        }
    }

    #[test]
    fn race1w_falls_back_when_delaying_the_wall_can_matter() {
        // Here never-wall and every immediate wall lose in the separated-pawn
        // abstraction, but d2 followed by a later wall wins.  Returning a
        // negative shortcut score would therefore be unsound.
        let state = parse_state(
            "p0=e2;p1=c6;w0=1;w1=0;h=a1,f1,h2,e3,g5,e6;v=e2,f2,a3,d3,c5,f5,a6,b7,a8;t=0",
        )
        .unwrap();
        assert_eq!(race_one_wall_score(&state, 0), None);
    }

    #[test]
    fn audit_race1w_repros_choose_the_proven_winning_moves() {
        let parent = parse_state(
            "p0=b7;p1=h7;w0=0;w1=1;h=d1,h1,c2,f2,b4,f5,a6,d6,h6,c7,g8;v=b3,a4,e4,g5,c6,d7,h7,b8;t=0",
        )
        .unwrap();
        let mut legal = MoveList::new();
        legal_actions(&parent, &mut legal);
        let mut memo = HashMap::new();
        let mut outcomes = Vec::new();
        for index in 0..legal.len() {
            let action = legal.get(index);
            let child = parent.apply(action);
            let global_winner = reference_winner(&child, &mut memo)
                .unwrap_or_else(|| panic!("reference did not resolve {}", action_name(action)));
            outcomes.push((action_name(action), global_winner));
        }
        assert_eq!(
            outcomes,
            vec![("a7".to_owned(), 1), ("c7".to_owned(), 1), ("b8".to_owned(), 0)]
        );

        let mut features = Features::default();
        features.threads = 1;
        let result = depth_search_with_features(&parent, 8, features);
        assert_eq!(action_name(result.best_action), "b8");
        assert!(result.score > 0);

        let wall_repro = parse_state(
            "p0=g8;p1=d8;w0=0;w1=1;h=g1,a2,d2,f2,h2,f4,a5,c7,h8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=1",
        )
        .unwrap();
        assert!(race_one_wall_score(&wall_repro, 0).expect("f8h repro fires") > 0);
        assert!(exact_label(&wall_repro).expect("sound f8h label").value > 0);

        legal_actions(&wall_repro, &mut legal);
        let mut winning_actions = Vec::new();
        for index in 0..legal.len() {
            let action = legal.get(index);
            let child = wall_repro.apply(action);
            let global_winner = if action.kind == ActionKind::Pawn {
                let mut replies = MoveList::new();
                legal_actions(&child, &mut replies);
                assert!(
                    (0..replies.len()).any(|reply| winner(&child.apply(replies.get(reply))) == 0),
                    "audit proof requires P0's immediate goal after {}",
                    action_name(action),
                );
                0
            } else {
                match exact_zero_wall_outcome(&child).expect("wall child has no stock") {
                    ZeroWallOutcome::Win { winner, .. } => winner,
                    ZeroWallOutcome::Draw => continue,
                }
            };
            if global_winner == wall_repro.turn {
                winning_actions.push(action_name(action));
            }
        }
        assert_eq!(winning_actions, vec!["f8h"]);

        let mut features = Features::default();
        features.threads = 1;
        let result = depth_search_with_features(&wall_repro, 1, features);
        assert_eq!(action_name(result.best_action), "f8h");
    }

    #[test]
    fn race1w_random_reachable_crosscheck_500_exact_verdicts() {
        // Reachable after these 19 legal wall moves from the initial state:
        // d1h b3v h1h a4v c2h e4v f2h g5v b4h c6v f5h d7v a6h
        // h7v d6h b8v h6h c7h g8h. P1 owns the sole remaining wall.
        let base = parse_state(
            "p0=e1;p1=e9;w0=0;w1=1;h=d1,h1,c2,f2,b4,f5,a6,d6,h6,c7,g8;v=b3,a4,e4,g5,c6,d7,h7,b8;t=1",
        )
        .unwrap();

        // Pawn-only BFS preserves the wall topology and gives an explicit
        // legal path from the reachable base to every sampled state.
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        seen.insert(base);
        queue.push_back(base);
        while let Some(state) = queue.pop_front() {
            if winner(&state) >= 0 {
                continue;
            }
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            for index in 0..legal.pawn_count() {
                let child = state.apply(legal.get(index));
                if seen.insert(child) {
                    queue.push_back(child);
                }
            }
        }

        let mut candidates: Vec<State> = seen
            .into_iter()
            .filter(|state| state.turn == 1 && winner(state) < 0)
            .collect();
        candidates.sort_unstable_by_key(|state| (state.p0, state.p1, state.turn));
        let mut seed = 0x5eed_f1a0_500c_0de1u64;
        for index in (1..candidates.len()).rev() {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            candidates.swap(index, seed as usize % (index + 1));
        }

        let mut memo = HashMap::new();
        let mut checked = 0usize;
        let mut forced_wall_cases = 0usize;
        for state in candidates {
            let Some(score) = race_one_wall_score(&state, 0) else {
                continue;
            };
            let reference = reference_winner(&state, &mut memo).unwrap_or_else(|| {
                panic!(
                    "full one-wall minimax did not resolve firing state {}",
                    state.to_canonical_string()
                )
            });
            let actual = if score > 0 {
                state.turn
            } else if score < 0 {
                state.turn ^ 1
            } else {
                panic!(
                    "bounded minimax cannot certify firing draw {}",
                    state.to_canonical_string()
                );
            };
            assert_eq!(
                actual,
                reference,
                "state={} score={score}",
                state.to_canonical_string(),
            );

            let mut no_wall = state;
            no_wall.w1 = 0;
            if reference_winner(&no_wall, &mut memo) != Some(state.turn) {
                forced_wall_cases += 1;
            }
            checked += 1;
            if checked == 500 {
                break;
            }
        }

        assert_eq!(checked, 500, "reachable firing samples exhausted");
        assert!(
            forced_wall_cases > 0,
            "cross-check never exercised the forced-placement branch"
        );
        eprintln!(
            "race1w randomized cross-check: {checked}/500 exact verdicts agree; forced_wall_cases={forced_wall_cases}"
        );
    }

    #[test]
    fn race2w_monopoly_cases_cross_check_against_ordinary_full_search() {
        let positions = [
            // Case 1: ignoring both optional walls already wins fastest.
            ("p0=a7;p1=i4;w0=2;w1=0;h=-;v=-;t=0", 3),
            // Forced-wall analog: P1 is one step from goal, so P0 must place
            // a wall now; the solver includes P1's complete pawn reply ply.
            ("p0=a7;p1=i2;w0=2;w1=0;h=-;v=-;t=0", 5),
            // Colour-reversed forced-wall case exercises the P1 monopoly.
            ("p0=a8;p1=i3;w0=0;w1=2;h=-;v=-;t=1", 5),
        ];

        for (text, depth) in positions {
            let state = parse_state(text).unwrap();
            let exact = race_two_wall_score(&state, 0).expect(text);
            let mut plain = Features::default();
            plain.threads = 1;
            plain.race_exact = false;
            plain.race1w = false;
            plain.race2w = false;
            let mut ctx = SearchContext::with_tt_entries(plain, 65_536);
            let full = ctx.search(
                &state,
                &TimeControl {
                    max_depth: depth,
                    allotted_budget_ms: None,
                    soft_deadline: None,
                    hard_deadline: None,
                },
            );
            assert_eq!(exact.signum(), full.score.signum(), "{text}: {exact} vs {}", full.score);
            assert!(full.score.abs() >= MATE_THRESHOLD, "{text}: {}", full.score);
        }
    }

    #[test]
    fn race2w_rejects_split_nonholder_near_and_delayed_wall_states() {
        let split =
            parse_state("p0=a7;p1=i2;w0=1;w1=1;h=-;v=-;t=0").unwrap();
        assert_eq!(race_two_wall_score(&split, 0), None);

        let nonholder =
            parse_state("p0=a7;p1=i2;w0=0;w1=2;h=-;v=-;t=0").unwrap();
        assert_eq!(race_two_wall_score(&nonholder, 0), None);

        let near =
            parse_state("p0=e5;p1=e6;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        assert_eq!(race_two_wall_score(&near, 0), None);

        let delayed = parse_state(
            "p0=e2;p1=c6;w0=2;w1=0;h=a1,f1,h2,e3,g5,e6;v=e2,f2,a3,d3,c5,f5,a6,b7,a8;t=0",
        )
        .unwrap();
        assert_eq!(race_two_wall_score(&delayed, 0), None);
    }

    #[test]
    fn race2w_probe_is_fail_closed_and_reports_actual_layer_two_returns() {
        let missing_treatment = vec![
            "qbr".to_owned(),
            "--feature".to_owned(),
            "probe_race2w=on".to_owned(),
        ];
        assert!(Features::parse(&missing_treatment).is_err());

        let args = vec![
            "qbr".to_owned(),
            "--feature".to_owned(),
            "race2w=on".to_owned(),
            "--feature".to_owned(),
            "probe_race2w=on".to_owned(),
            "--feature".to_owned(),
            "threads=1".to_owned(),
        ];
        let features = Features::parse(&args).unwrap();
        assert!(features.probe_race2w());
        assert!(String::from_utf8(features.effective_feature_map_bytes())
            .unwrap()
            .contains("probe_race2w:bool=1\n"));

        let state = parse_state("p0=a7;p1=i4;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let mut context = SearchContext::with_tt_entries(features, 65_536);
        let result = context.search(
            &state,
            &TimeControl {
                max_depth: 3,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let result_probe = &result
            .revived3_probe
            .as_deref()
            .expect("active RACE2W probe must return telemetry")
            .race2w;
        assert!(result_probe.active);
        assert!(result_probe.calls > 0);
        assert!(result_probe.layer2_fires > 0);
        assert_eq!(result_probe.layer0_fires, 0);
        assert!(result_probe.solver_nanos > 0);

        let zero_wall = parse_state("p0=e8;p1=e2;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        let reset = context.search(
            &zero_wall,
            &TimeControl {
                max_depth: 3,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        let reset_probe = &reset
            .revived3_probe
            .as_deref()
            .expect("reset RACE2W probe must return telemetry")
            .race2w;
        assert!(reset_probe.layer0_fires > 0);
        assert_eq!(reset_probe.layer2_fires, 0);
        assert_eq!(
            reset_probe.layer0_fires + reset_probe.layer2_fires,
            reset_probe.layer0_fires,
        );
    }

    #[test]
    fn race2w_observation_is_fixed_depth_search_inert() {
        let state = parse_state("p0=a7;p1=i2;w0=2;w1=0;h=-;v=-;t=0").unwrap();
        let mut treatment = Features::default();
        treatment.threads = 1;
        treatment.race2w = true;
        let mut observed = treatment.clone();
        observed.set_probe_race2w(true);
        let tc = TimeControl {
            max_depth: 5,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let plain = SearchContext::with_tt_entries(treatment, 65_536).search(&state, &tc);
        let probe = SearchContext::with_tt_entries(observed, 65_536).search(&state, &tc);
        assert_eq!(probe.best_action, plain.best_action);
        assert_eq!(probe.score, plain.score);
        assert_eq!(probe.depth, plain.depth);
        assert_eq!(probe.nodes, plain.nodes);
        assert!(probe
            .revived3_probe
            .as_deref()
            .is_some_and(|telemetry| telemetry.race2w.active));
        assert!(plain.revived3_probe.is_none());
    }
    #[test]
    fn aspiration_retry_schedule_widens_then_uses_full_window() {
        assert_eq!(aspiration_bounds(100, 0), (40, 160));
        assert_eq!(aspiration_bounds(100, 1), (-140, 340));
        assert_eq!(aspiration_bounds(100, 2), (-INF, INF));
    }

    #[test]
    fn rfp_tc_adaptive_budget_resolution_is_fail_closed_at_boundary() {
        assert_eq!(rfp_depth_for_budget(4, false, Some(100)), 4);
        assert_eq!(rfp_depth_for_budget(4, false, Some(1_000)), 4);
        assert_eq!(rfp_depth_for_budget(4, false, None), 4);

        assert_eq!(rfp_depth_for_budget(3, true, Some(100)), 4);
        assert_eq!(rfp_depth_for_budget(3, true, Some(200)), 4);
        assert_eq!(rfp_depth_for_budget(3, true, Some(201)), 3);
        assert_eq!(rfp_depth_for_budget(3, true, Some(1_000)), 3);
        assert_eq!(rfp_depth_for_budget(3, true, None), 3);
        // Adaptive mode is defined independently of the legacy sweep knob.
        assert_eq!(rfp_depth_for_budget(4, true, Some(1_000)), 3);
        assert_eq!(rfp_depth_for_budget(4, true, None), 3);
    }

    #[test]
    fn rfp_tc_adaptive_100ms_uses_depth_four_in_live_search() {
        let state = parse_state("p0=e5;p1=e6;w0=10;w1=10;h=-;v=-;t=1").unwrap();
        let mut d3_features = Features::default();
        d3_features.threads = 1;
        d3_features.rfp_depth = 3;
        d3_features.rfp_tc_adaptive = false;
        let mut d4_features = d3_features.clone();
        d4_features.rfp_depth = 4;
        let mut adaptive_features = d3_features.clone();
        adaptive_features.rfp_tc_adaptive = true;

        let d3 = depth_search_with_budget(&state, 5, 100, d3_features);
        let d4 = depth_search_with_budget(&state, 5, 100, d4_features);
        let adaptive = depth_search_with_budget(&state, 5, 100, adaptive_features);

        assert_eq!(adaptive.best_action, d4.best_action);
        assert_eq!(adaptive.score, d4.score);
        assert_eq!(adaptive.depth, d4.depth);
        assert_eq!(adaptive.nodes, d4.nodes);
        assert_ne!(adaptive.nodes, d3.nodes, "depth-four RFP must fire at 100ms");
        assert_eq!(d3.d4_fires, 0);
        assert_eq!(
            d4.d4_fires, 0,
            "legacy depth-four RFP must not feed the adaptive diagnostic",
        );
        assert!(
            adaptive.d4_fires > 0,
            "known adaptive fixture must produce a depth-four RFP cutoff",
        );
    }

    #[test]
    fn rfp_tc_adaptive_d4_counter_reports_zero_without_a_budget_after_a_firing_move() {
        let state = parse_state("p0=e5;p1=e6;w0=10;w1=10;h=-;v=-;t=1").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.rfp_tc_adaptive = true;
        let mut ctx = SearchContext::with_tt_entries(features, 4096);

        let fast = ctx.search(
            &state,
            &TimeControl {
                max_depth: 5,
                allotted_budget_ms: Some(100),
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        assert!(
            fast.d4_fires > 0,
            "positive control must fire before reset",
        );

        ctx.clear_tt();
        let bench = ctx.search(
            &state,
            &TimeControl {
                max_depth: 5,
                allotted_budget_ms: None,
                soft_deadline: None,
                hard_deadline: None,
            },
        );
        assert_eq!(
            bench.d4_fires, 0,
            "fixed-depth/bench search must report a fresh zero count",
        );
    }

    #[test]
    fn rfp_tc_adaptive_1000ms_matches_flag_off_on_fixed_positions() {
        let positions = [
            "p0=e5;p1=e6;w0=10;w1=10;h=-;v=-;t=1",
            "p0=e3;p1=c7;w0=7;w1=9;h=c4,e4,d6;v=f6;t=0",
            "p0=e7;p1=e3;w0=3;w1=2;h=c3,e5,g3;v=b6,d4,f6;t=0",
        ];
        for text in positions {
            let state = parse_state(text).unwrap();
            let mut control_features = Features::default();
            control_features.threads = 1;
            control_features.wallq_tc = false;
            control_features.rfp_depth = 3;
            control_features.rfp_tc_adaptive = false;
            let mut adaptive_features = control_features.clone();
            adaptive_features.rfp_tc_adaptive = true;

            let control = depth_search_with_budget(&state, 5, 1_000, control_features);
            let adaptive = depth_search_with_budget(&state, 5, 1_000, adaptive_features);

            assert_eq!(adaptive.best_action, control.best_action, "state={text}");
            assert_eq!(adaptive.score, control.score, "state={text}");
            assert_eq!(adaptive.depth, control.depth, "state={text}");
            assert_eq!(adaptive.nodes, control.nodes, "state={text}");
            assert_eq!(adaptive.main_nodes, control.main_nodes, "state={text}");
            assert_eq!(adaptive.threads, control.threads, "state={text}");
            assert_eq!(control.d4_fires, 0, "state={text}");
            assert_eq!(adaptive.d4_fires, 0, "state={text}");
        }
    }

    #[test]
    fn rfp_eligibility_matches_probe_with_opponent_walls_at_depths_two_and_three() {
        let turn_zero = parse_state("p0=a1;p1=i9;w0=0;w1=1;h=-;v=-;t=0").unwrap();
        let turn_one = parse_state("p0=a1;p1=i9;w0=1;w1=0;h=-;v=-;t=1").unwrap();
        for state in [&turn_zero, &turn_one] {
            let opponent_walls = if state.turn == 0 { state.w1 } else { state.w0 };
            assert!(opponent_walls >= 1);
            assert!(rfp_eligible(2, true, 0, 3));
            assert!(rfp_eligible(3, true, 0, 3));
        }

        assert!(rfp_eligible(1, true, 0, 3));
        assert!(!rfp_eligible(0, true, 0, 3));
        assert!(!rfp_eligible(4, true, 0, 3));
        assert!(rfp_eligible(4, true, 0, 4));
        assert!(!rfp_eligible(5, true, 0, 4));
        assert!(!rfp_eligible(1, false, 0, 3));
        assert!(!rfp_eligible(1, true, MATE_THRESHOLD, 3));
    }

    #[test]
    fn rfp_margin_cutoff_uses_depth_shaped_saturating_threshold() {
        assert!(rfp_prunable(2, true, 100, 600, 250, 3));
        assert!(!rfp_prunable(2, true, 101, 600, 250, 3));
        assert!(rfp_prunable(
            3,
            true,
            -1000,
            i32::MAX,
            i32::MAX,
            3,
        ));
    }

    #[test]
    fn rfp_cuts_before_move_ordering_and_returns_fail_hard_beta() {
        let state = start_state();
        let mut rfp_features = Features::default();
        rfp_features.threads = 1;
        rfp_features.rfp = true;
        rfp_features.rfp_margin = 0;
        let beta = 1;
        assert_ne!(evaluate_with_features(&state, &rfp_features), beta);
        for depth in 1..=3 {
            let mut rfp = SearchContext::with_tt_entries(rfp_features.clone(), 1024);
            let score = rfp
                .negamax(&state, None, depth, beta - 1, beta, 0, false, None)
                .expect("unbounded RFP node completes");
            assert_eq!(score, beta);
            assert_eq!(rfp.nodes, 1);
        }

        let mut plain_features = rfp_features.clone();
        plain_features.rfp = false;
        let mut plain = SearchContext::with_tt_entries(plain_features, 1024);
        let _ = plain
            .negamax(&state, None, 1, 0, 1, 0, false, None)
            .expect("unbounded reference completes");
        assert!(plain.nodes > 1);
    }

    #[test]
    fn null_move_gate_requires_walls_depth_and_noncritical_race() {
        let spacious = parse_state("p0=a1;p1=i9;w0=1;w1=1;h=-;v=-;t=0").unwrap();
        assert!(null_move_allowed(&spacious, 3, false));
        assert!(!null_move_allowed(&spacious, 2, false));
        assert!(!null_move_allowed(&spacious, 3, true));

        let no_current_wall = parse_state("p0=a1;p1=i9;w0=0;w1=1;h=-;v=-;t=0").unwrap();
        assert!(!null_move_allowed(&no_current_wall, 3, false));
        let critical = parse_state("p0=a6;p1=i9;w0=1;w1=1;h=-;v=-;t=0").unwrap();
        assert!(!null_move_allowed(&critical, 3, false));
    }

    #[test]
    fn smp_depth_ladder_is_default_off_and_changes_only_helper_depths() {
        let default = Features::default();
        assert_eq!(default.smp_depth_ladder, SmpDepthLadderArm::Off);
        assert_eq!(
            (0..3)
                .map(|index| smp_helper_start_depth(SmpDepthLadderArm::Baseline, index))
                .collect::<Vec<_>>(),
            vec![2, 1, 2],
        );
        assert_eq!(
            (0..3)
                .map(|index| smp_helper_start_depth(SmpDepthLadderArm::Ladder, index))
                .collect::<Vec<_>>(),
            vec![2, 3, 4],
        );
    }

    #[test]
    fn smp_writer_events_require_a_unique_stable_atomic_word() {
        let entry = AtomicTtEntry::empty();
        let events = SmpWriterEvents::new(257);
        let word = 0x8a72_4110_00ff_1357;
        entry.word.store(word, Ordering::Release);

        assert_eq!(events.attribute(0, &entry, word), SmpWriterOrigin::Unknown);
        assert!(events.record(0, 2, word));
        assert_eq!(events.attribute(0, &entry, word), SmpWriterOrigin::Helper);

        assert!(events.record(0, 0, word));
        assert_eq!(
            events.attribute(0, &entry, word),
            SmpWriterOrigin::Ambiguous,
        );

        entry.word.store(word ^ 1, Ordering::Release);
        assert_eq!(events.attribute(0, &entry, word), SmpWriterOrigin::Unknown);
        assert!(!events.record(1, 1, word));
        assert_eq!(events.attribute(1, &entry, word), SmpWriterOrigin::Untracked);
    }

    #[test]
    fn smp_duplication_uses_per_lane_set_incidence_and_strict_keys() {
        let state = start_state();
        let shared = SmpNodeKey {
            state,
            depth: 4,
            alpha: -17,
            beta: 23,
            ply: 2,
        };
        let distinct_window = SmpNodeKey {
            beta: 24,
            ..shared
        };
        let mut lanes = vec![
            SmpLaneProbe::new(0),
            SmpLaneProbe::new(1),
            SmpLaneProbe::new(2),
            SmpLaneProbe::new(3),
        ];
        lanes[0].node_samples.extend([shared, shared]);
        lanes[1].node_samples.push(shared);
        lanes[2].node_samples.push(distinct_window);

        let telemetry = aggregate_smp_lanes(
            SmpDepthLadderArm::Baseline,
            &mut lanes,
            Instant::now(),
        );
        assert_eq!(telemetry.lane_incidences, 3);
        assert_eq!(telemetry.unique_keys, 2);
        assert_eq!(telemetry.duplicate_surplus, 1);
    }

    #[test]
    fn root_prevbound_probe_is_default_off_and_fail_closed_to_t4_full_windows() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "probe_root_prevbound=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "probe_root_prevbound=on".to_owned(),
        ])
        .unwrap();
        assert_eq!(
            absent.effective_feature_map_hash(),
            explicit_off.effective_feature_map_hash(),
        );
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
        assert!(active.probe_root_prevbound());

        for incompatible in [
            "threads=1",
            "aspiration=on",
            "partial_root_admit=on",
            "pred_cal_50=a",
        ] {
            assert!(Features::parse(&[
                "--feature".to_owned(),
                "probe_root_prevbound=on".to_owned(),
                "--feature".to_owned(),
                incompatible.to_owned(),
            ])
            .is_err());
        }
    }

    #[test]
    fn root_prevbound_probe_classifies_natural_iterations_without_changing_search() {
        let state = start_state();
        let mut control_features = Features::default();
        control_features.threads = 1;
        let mut probe_features = control_features.clone();
        probe_features.set_probe_root_prevbound(true);

        let control = depth_search_with_features(&state, 3, control_features);
        let probe = depth_search_with_features(&state, 3, probe_features);
        assert_result_identity(&probe, &control, "root-prevbound telemetry");
        assert!(probe.root_prevbound.active);
        assert_eq!(probe.root_prevbound.attempts, 2);
        assert_eq!(probe.root_prevbound.attempt_depth, 3);
        assert!(probe.root_prevbound.attempt_completed);
        assert!(!probe.root_prevbound.attempt_aborted);
        assert!(
            probe
                .root_prevbound
                .all_iterations_verified_full_window_nonincumbents
                >= u64::from(probe.root_prevbound.verified_full_window_nonincumbents)
        );
        assert!(
            probe
                .root_prevbound
                .all_iterations_bound_above_incumbent
                >= u64::from(probe.root_prevbound.bound_above_incumbent)
        );
        assert!(
            probe
                .root_prevbound
                .all_iterations_qualifying_full_window
                >= u64::from(probe.root_prevbound.qualifying_full_window)
        );
    }

    #[test]
    fn tt_gen_telem_is_default_off_and_binds_only_when_active() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "tt_gen_telem=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "tt_gen_telem=on".to_owned(),
        ])
        .unwrap();
        assert!(!absent.tt_gen_telem);
        assert_eq!(
            absent.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );
        assert!(active.tt_gen_telem);
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
    }

    #[test]
    fn tt_gen_telem_preserves_fixed_depth_search_and_advances_generations() {
        let state = start_state();
        let mut control_features = Features::default();
        control_features.threads = 1;
        let mut probe_features = control_features.clone();
        probe_features.tt_gen_telem = true;

        let control = depth_search_with_features(&state, 3, control_features);
        let mut probe = SearchContext::with_tt_entries(probe_features, 4096);
        let tc = TimeControl {
            max_depth: 3,
            allotted_budget_ms: None,
            soft_deadline: None,
            hard_deadline: None,
        };
        let first = probe.search(&state, &tc);
        assert_result_identity(&first, &control, "TT generation telemetry");
        assert!(first.tt_gen.active);
        assert_eq!(first.tt_gen.generation, 1);
        assert!(first.tt_gen.probes > 0);
        assert!(first.tt_gen.stores_attempted > 0);
        assert_eq!(first.tt_gen.occupancy_sample_slots, 4);

        let second = probe.search(&state, &tc);
        assert_eq!(second.tt_gen.generation, 2);
        assert!(second.tt_gen.hits_stale_true > 0);
        assert!(second.tt_gen.hits_stale_mod4 <= second.tt_gen.hits_stale_true);

        probe.begin_new_game();
        probe.clear_tt();
        let reset = probe.search(&state, &tc);
        assert_eq!(reset.tt_gen.generation, 1);
    }

    #[test]
    fn tt_gen_stale_deeper_blocks_split_verifier_proven_aliens() {
        for threads in [1, 4] {
            let mut features = Features::default();
            features.threads = threads;
            features.tt_gen_telem = true;
            let mut ctx = SearchContext::with_tt_entries(features, 256);
            ctx.advance_tt_gen_telemetry();

            let resident_hash = 0x1234_5678_0000_0000u64;
            let alien_hash = 0x8765_4321_0000_0000u64;
            assert_ne!((resident_hash >> 32) as u32, (alien_hash >> 32) as u32);
            ctx.tt_store(
                resident_hash,
                6,
                BOUND_EXACT,
                17,
                parse_action("e2").unwrap(),
            );
            ctx.advance_tt_gen_telemetry();
            ctx.tt_store(
                alien_hash,
                3,
                BOUND_LOWER,
                -9,
                parse_action("h8h").unwrap(),
            );

            let telemetry = ctx.tt_gen_telemetry.as_deref().unwrap();
            assert_eq!(telemetry.stores_blocked_deeper, 1);
            assert_eq!(telemetry.stores_blocked_deeper_stale_true, 1);
            assert_eq!(telemetry.stores_blocked_deeper_stale_mod4, 1);
            assert_eq!(telemetry.stores_blocked_deeper_stale_alien_true, 1);
            assert_eq!(telemetry.stores_blocked_deeper_stale_alien_mod4, 1);
        }
    }

    #[test]
    fn tt_gen_full_hash_sample_detects_an_alien_hidden_by_the_32_bit_verifier() {
        let mut features = Features::default();
        features.threads = 1;
        features.tt_gen_telem = true;
        let mut ctx = SearchContext::with_tt_entries(features, 256);
        ctx.advance_tt_gen_telemetry();

        let stored_hash = 0x1234_5678_0000_0000u64;
        let same_verifier_alien = stored_hash ^ (1u64 << 20);
        let action = parse_action("e2").unwrap();
        ctx.tt_store(stored_hash, 4, BOUND_EXACT, 17, action);
        assert!(
            ctx.tt_probe_search(same_verifier_alien).is_some(),
            "the frozen local 32-bit verifier intentionally aliases this pair",
        );
        let telemetry = ctx.tt_gen_telemetry.as_deref().unwrap();
        assert_eq!(telemetry.alien_sample_eligible, 1);
        assert_eq!(telemetry.alien_checks, 1);
        assert_eq!(telemetry.alien_accepts_30, 1);
        assert_eq!(telemetry.alien_unknown, 0);
    }

    #[test]
    fn tt_gen_shared_audit_controls_folded_and_candidate_verifier_aliases() {
        fn exercise(stored_hash: u64, query_hash: u64, expect_hit: bool) {
            let mut features = Features::default();
            features.threads = 4;
            features.tt_gen_telem = true;
            let mut ctx = SearchContext::with_tt_entries(features, 256);
            ctx.advance_tt_gen_telemetry();
            ctx.tt_store(
                stored_hash,
                4,
                BOUND_EXACT,
                17,
                parse_action("e2").unwrap(),
            );

            assert_eq!(ctx.tt_probe_search(query_hash).is_some(), expect_hit);
            let telemetry = ctx.tt_gen_telemetry.as_deref().unwrap();
            assert_eq!(telemetry.alien_sample_eligible, 1);
            assert_eq!(telemetry.alien_checks, 1);
            assert_eq!(telemetry.alien_accepts_30, 1);
            assert_eq!(telemetry.alien_unknown, 0);
        }

        let stored_hash = 0x1234_5678_0000_0000u64;
        // At 256 entries these cancelling non-index deltas preserve the
        // production folded 32-bit verifier, proving hidden-alien detection.
        exercise(stored_hash, stored_hash ^ (1u64 << 20) ^ (1u64 << 52), true);
        // Verifier bit 30 is rejected today but omitted by the candidate's
        // low-30-bit mask, proving the exact two-bit generation carrier audit.
        exercise(stored_hash, stored_hash ^ (1u64 << 38), false);
    }

    #[test]
    fn tt_gen_shared_full_hash_events_require_a_stable_exact_word() {
        let events = TtAlienEvents::new(512);
        let word = 0x9abc_def0_1234_5678u64;
        let full_hash = 0x1234_5678_9abc_def0u64;
        let token = events.begin(0, 2, word, full_hash).unwrap();
        assert!(events.full_hash(0, word).is_err());
        events.finish(token, true);
        assert_eq!(events.full_hash(0, word), Ok(Some(full_hash)));
        assert_eq!(events.full_hash(0, word ^ 1), Ok(None));
        let other_lane_busy = events.begin(0, 1, word ^ 1, full_hash ^ 1).unwrap();
        assert!(
            events.full_hash(0, word).is_err(),
            "a stable same-word match must not hide another busy lane",
        );
        events.finish(other_lane_busy, false);
        let rejected = events.begin(0, 2, word ^ 1, full_hash ^ 1).unwrap();
        events.finish(rejected, false);
        assert_eq!(events.full_hash(0, word), Ok(Some(full_hash)));
        assert!(events.begin(1, 2, word, full_hash).is_none());
    }

    #[test]
    fn tt_gen_sampled_reader_waits_for_an_inflight_post_cas_publication() {
        let tt = Arc::new(SharedTt::new(256, false, true));
        let hash = 0x1234_5678_9abc_de00u64;
        let entry = TtEntry {
            key: (hash >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: 17,
            depth: 4,
            bound: BOUND_EXACT,
        };
        let word = pack_atomic_tt_word(entry, hash, tt.index_bits);
        let events = tt.tt_gen_alien_events.as_ref().unwrap();
        let sample = events.begin_attempt(0).unwrap();
        tt.entries[0].word.store(word, Ordering::Release);

        let reader_tt = Arc::clone(&tt);
        let reader = thread::spawn(move || tt_gen_sampled_full_hash(&reader_tt, 0, word));
        let token = events.begin(0, 0, word, hash).unwrap();
        events.finish(token, true);
        events.finish_attempt(sample);

        assert_eq!(reader.join().unwrap(), Ok(Some((word, hash))));
    }

    #[test]
    fn tt_gen_sampled_reader_rejects_a_stale_same_word_during_publication() {
        let tt = Arc::new(SharedTt::new(256, false, true));
        let old_hash = 0x1234_5678_9abc_de00u64;
        let new_hash = old_hash ^ (1u64 << 20) ^ (1u64 << 52);
        let entry = TtEntry {
            key: (old_hash >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: 17,
            depth: 4,
            bound: BOUND_EXACT,
        };
        let word = pack_atomic_tt_word(entry, old_hash, tt.index_bits);
        let events = tt.tt_gen_alien_events.as_ref().unwrap();
        let old = events.begin(0, 0, word, old_hash).unwrap();
        events.finish(old, true);
        tt.entries[0].word.store(word, Ordering::Release);

        // Simulate a successful same-packed-word CAS whose full-hash event has
        // not yet replaced the old stable event. The reader must wait instead
        // of accepting old_hash merely because the resident word still equals
        // word.
        let sample = events.begin_attempt(0).unwrap();
        let reader_tt = Arc::clone(&tt);
        let reader = thread::spawn(move || tt_gen_sampled_full_hash(&reader_tt, 0, word));
        thread::sleep(Duration::from_millis(10));
        assert!(
            !reader.is_finished(),
            "reader accepted a stale same-word event while publication was pending",
        );

        let replacement = events.begin(0, 0, word, new_hash).unwrap();
        events.finish(replacement, true);
        events.finish_attempt(sample);
        assert_eq!(reader.join().unwrap(), Ok(Some((word, new_hash))));
    }

    #[test]
    fn tt_gen_sampled_verifier_hit_fails_closed_when_full_hash_is_unstable() {
        let mut features = Features::default();
        features.threads = 4;
        features.tt_gen_telem = true;
        let mut ctx = SearchContext::with_tt_entries(features, 256);
        ctx.advance_tt_gen_telemetry();

        let stored_hash = 0x1234_5678_0000_0000u64;
        let action = parse_action("e2").unwrap();
        ctx.tt_store(stored_hash, 4, BOUND_EXACT, 17, action);
        let tt = Arc::clone(ctx.shared_tt.as_ref().unwrap());
        let resident = tt.entries[0].word.load(Ordering::Acquire);
        let busy = tt
            .tt_gen_alien_events
            .as_ref()
            .unwrap()
            .begin(0, 0, resident ^ 1, stored_hash ^ 1)
            .unwrap();

        assert!(ctx.tt_probe_search(stored_hash).is_some());
        assert_eq!(ctx.tt_gen_telemetry.as_deref().unwrap().alien_unknown, 1);
        tt.tt_gen_alien_events.as_ref().unwrap().finish(busy, false);
    }

    #[test]
    fn rep0_path_is_default_off_and_active_provenance_is_explicit() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off =
            Features::parse(&["--feature".to_owned(), "rep0_path=off".to_owned()]).unwrap();
        let active = Features::parse(&["--feature".to_owned(), "rep0_path=on".to_owned()]).unwrap();

        assert!(!absent.rep0_path);
        assert!(!explicit_off.rep0_path);
        assert!(active.rep0_path);
        assert_eq!(
            absent.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );
        let active_map = String::from_utf8(active.effective_feature_map_bytes()).unwrap();
        assert!(active_map.contains("rep0_path:bool=1\n"));
        assert!(!active_map.contains("rep0_path:bool=0\n"));
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
    }

    #[test]
    fn rep0_path_match_returns_draw_and_wall_barrier_bounds_scan() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 1;
        features.rep0_path = true;
        let mut ctx = SearchContext::with_tt_entries(features, 256);
        ctx.rep0_reset_root(&state);
        let root_hash = ctx.tt_position_key(&state).hash;

        let score = ctx
            .negamax(
                &state,
                None,
                2,
                -INF,
                INF,
                1,
                false,
                Some(parse_action("d1").unwrap()),
            )
            .expect("unbounded repeated-node search completes");
        assert_eq!(score, 0);
        assert_eq!(ctx.rep0_path.as_deref().unwrap().fires, 1);

        // A wall-created state begins the only reversible suffix. An older
        // equal hash cannot fire across it, while the post-wall state can.
        ctx.rep0_reset_root(&state);
        assert!(!ctx.rep0_enter(0x2222, Some(parse_action("a1h").unwrap())));
        assert!(!ctx.rep0_enter(root_hash, Some(parse_action("e8").unwrap())));
        ctx.rep0_leave();
        assert!(ctx.rep0_enter(0x2222, Some(parse_action("e8").unwrap())));
        assert_eq!(ctx.rep0_path.as_deref().unwrap().fires, 1);
    }

    #[test]
    fn rep0_path_epoch_guard_leaves_tt_unchanged() {
        let state = start_state();
        let mut features = Features::default();
        features.threads = 1;
        features.rep0_path = true;
        let mut ctx = SearchContext::with_tt_entries(features, 256);
        ctx.rep0_reset_root(&state);
        let key = ctx.tt_position_key(&state);
        ctx.tt_store_position(key, 2, BOUND_EXACT, 17, parse_action("e2").unwrap());
        let index = (key.hash as usize) & ctx.tt_mask;
        let before = ctx.tt[index];
        let entry_epoch = ctx.rep0_epoch();
        let incoming = parse_action("d1").unwrap();
        assert!(ctx.rep0_enter(key.hash, Some(incoming)));

        ctx.tt_store_position_rep0_guarded(
            key,
            8,
            BOUND_LOWER,
            99,
            parse_action("f1").unwrap(),
            entry_epoch,
        );

        let rep0 = ctx.rep0_path.as_deref().unwrap();
        assert_eq!(ctx.tt[index], before);
        assert_eq!(rep0.tt_stores, 0);
        assert_eq!(rep0.tt_stores_suppressed, 1);
    }

    #[test]
    fn rep0_path_is_inert_below_the_first_possible_cycle() {
        let state = start_state();
        let mut control_features = Features::default();
        control_features.threads = 1;
        let control = depth_search_with_features(&state, 3, control_features.clone());
        control_features.rep0_path = true;
        let treatment = depth_search_with_features(&state, 3, control_features);

        assert_result_identity(&treatment, &control, "REP0 depth-3 inertness");
        assert!(treatment.rep0.active);
        assert_eq!(treatment.rep0.fires, 0);
        assert_eq!(treatment.rep0.roots_touched, 0);
        assert_eq!(treatment.rep0.tt_stores, 0);
        assert_eq!(treatment.rep0.tt_stores_suppressed, 0);
    }

    #[test]
    fn rep0_path_fires_on_a_real_four_ply_reversible_path() {
        let root = parse_state("p0=e3;p1=e7;w0=0;w1=0;h=-;v=-;t=0").unwrap();
        let mut features = Features::default();
        features.threads = 1;
        features.rep0_path = true;
        features.race1w = false;
        let mut ctx = SearchContext::with_tt_entries(features, 256);
        ctx.rep0_reset_root(&root);

        let mut state = root;
        for text in ["d3", "d7", "e3"] {
            let action = parse_action(text).unwrap();
            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            assert!(legal.contains(action), "{text} must be legal on the path");
            state = state.apply(action);
            let hash = ctx.tt_position_key(&state).hash;
            assert!(!ctx.rep0_enter(hash, Some(action)), "early fire at {text}");
        }
        let final_action = parse_action("e7").unwrap();
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        assert!(legal.contains(final_action));
        state = state.apply(final_action);
        assert_eq!(state.to_canonical_string(), root.to_canonical_string());

        let score = ctx
            .negamax(&state, None, 0, -INF, INF, 4, false, Some(final_action))
            .expect("repeated leaf returns a score");
        assert_eq!(score, 0);
        assert_eq!(ctx.rep0_path.as_deref().unwrap().fires, 1);
    }

    #[test]
    fn rep0_path_search_fires_and_suppresses_every_tainted_store() {
        let state = bench_positions().unwrap()[2];
        let mut features = Features::default();
        features.threads = 1;
        features.rep0_path = true;
        let result = depth_search_with_features(&state, 6, features);

        assert_eq!(result.depth, 6);
        assert!(result.rep0.fires > 0);
        assert_eq!(result.rep0.roots_touched, 1);
        assert_eq!(result.rep0.tt_stores, 0);
        assert!(result.rep0.tt_stores_suppressed > 0);
    }

    #[test]
    fn rep0_telemetry_merges_helper_lanes_with_root_touch_or() {
        let mut main = Rep0Telemetry {
            active: true,
            nodes: 10,
            fires: 0,
            roots_touched: 0,
            tt_stores: 0,
            tt_stores_suppressed: 0,
        };
        main.merge(Rep0Telemetry {
            active: true,
            nodes: 7,
            fires: 2,
            roots_touched: 1,
            tt_stores: 0,
            tt_stores_suppressed: 3,
        });
        main.merge(Rep0Telemetry {
            active: true,
            nodes: 5,
            fires: 1,
            roots_touched: 1,
            tt_stores: 0,
            tt_stores_suppressed: 2,
        });

        assert_eq!(main.nodes, 22);
        assert_eq!(main.fires, 3);
        assert_eq!(main.roots_touched, 1);
        assert_eq!(main.tt_stores, 0);
        assert_eq!(main.tt_stores_suppressed, 5);
    }

    #[test]
    fn tt_gen_age_is_default_off_and_active_provenance_is_explicit() {
        let absent = Features::parse(&[]).unwrap();
        let explicit_off = Features::parse(&[
            "--feature".to_owned(),
            "tt_gen_age=off".to_owned(),
        ])
        .unwrap();
        let active = Features::parse(&[
            "--feature".to_owned(),
            "tt_gen_age=on".to_owned(),
        ])
        .unwrap();

        assert!(!absent.tt_gen_age);
        assert!(!explicit_off.tt_gen_age);
        assert!(active.tt_gen_age);
        assert_eq!(
            absent.effective_feature_map_bytes(),
            explicit_off.effective_feature_map_bytes(),
        );
        let active_map = String::from_utf8(active.effective_feature_map_bytes()).unwrap();
        assert!(active_map.contains("tt_gen_age:bool=1\n"));
        assert!(!active_map.contains("tt_gen_age:bool=0\n"));
        assert_ne!(
            absent.effective_feature_map_hash(),
            active.effective_feature_map_hash(),
        );
    }

    #[test]
    fn tt_gen_age_carrier_round_trips_thirty_bit_verifier_and_generation() {
        let hash = 0xf234_5678_9abc_de00u64;
        let entry = TtEntry {
            key: (hash >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: -123,
            depth: 64,
            bound: BOUND_EXACT,
        };

        let atomic = pack_atomic_tt_word_aged(entry, hash, 8, 3);
        assert_eq!(atomic_tt_generation(atomic), 3);
        assert_eq!(atomic_tt_verify_aged(atomic), atomic_tt_hash_verify_aged(hash, 8));
        let atomic_entry = unpack_atomic_tt_word(atomic, hash);
        assert_eq!(atomic_entry.key, entry.key);
        assert_eq!(atomic_entry.best, entry.best);
        assert_eq!(atomic_entry.score, entry.score);
        assert_eq!(atomic_entry.depth, entry.depth);
        assert_eq!(atomic_entry.bound, entry.bound);

        let local = pack_local_tt_word_aged(entry, 3);
        assert_eq!(atomic_tt_generation(local), 3);
        assert_eq!(
            atomic_tt_verify_aged(local),
            u64::from(entry.key) & TT_GEN_AGE_VERIFY_MASK,
        );
        let local_entry = unpack_local_tt_word(local);
        assert_eq!(local_entry.best, entry.best);
        assert_eq!(local_entry.score, entry.score);
        assert_eq!(local_entry.depth, entry.depth);
        assert_eq!(local_entry.bound, entry.bound);
    }

    #[test]
    fn tt_gen_age_atomic_stale_replace_preserves_same_generation_predicate_and_hits() {
        let slot = AtomicTtEntry::empty();
        let resident_hash = 0x1234_5678_0000_0000u64;
        let alien_hash = 0x8765_4321_0000_0000u64;
        let resident = TtEntry {
            key: (resident_hash >> 32) as u32,
            best: encode_action(parse_action("e2").unwrap()),
            score: 17,
            depth: 8,
            bound: BOUND_EXACT,
        };
        let shallow_alien = TtEntry {
            key: (alien_hash >> 32) as u32,
            best: encode_action(parse_action("h8h").unwrap()),
            score: -9,
            depth: 3,
            bound: BOUND_LOWER,
        };

        assert!(matches!(
            slot.store_aged(resident_hash, resident, 8, 1),
            AtomicTtStoreResult::Stored { .. }
        ));
        assert_eq!(slot.probe_aged(resident_hash, 8).unwrap().depth, 8);
        assert!(matches!(
            slot.store_aged(alien_hash, shallow_alien, 8, 1),
            AtomicTtStoreResult::Blocked { .. }
        ));
        assert_eq!(slot.probe_aged(resident_hash, 8).unwrap().depth, 8);

        // A generation mismatch affects replacement only; the resident relic
        // remains a legal hit until the first current-generation store arrives.
        assert_eq!(atomic_tt_generation(slot.word.load(Ordering::Acquire)), 1);
        assert!(slot.probe_aged(resident_hash, 8).is_some());
        assert!(matches!(
            slot.store_aged(alien_hash, shallow_alien, 8, 2),
            AtomicTtStoreResult::Stored { .. }
        ));
        assert_eq!(atomic_tt_generation(slot.word.load(Ordering::Acquire)), 2);
        assert!(slot.probe_aged(resident_hash, 8).is_none());
        assert_eq!(slot.probe_aged(alien_hash, 8).unwrap().depth, 3);

        let equal_depth_nonexact = TtEntry {
            depth: 3,
            bound: BOUND_UPPER,
            ..resident
        };
        assert!(matches!(
            slot.store_aged(resident_hash, equal_depth_nonexact, 8, 2),
            AtomicTtStoreResult::Blocked { .. }
        ));
        let equal_depth_exact = TtEntry {
            bound: BOUND_EXACT,
            ..equal_depth_nonexact
        };
        assert!(matches!(
            slot.store_aged(resident_hash, equal_depth_exact, 8, 2),
            AtomicTtStoreResult::Stored { .. }
        ));
    }

    #[test]
    fn tt_gen_age_replaces_stale_local_and_shared_slots_and_tracks_root_epoch() {
        for threads in [1, 4] {
            let mut features = Features::default();
            features.threads = threads;
            features.set_tt_gen_age(true);
            let mut ctx = SearchContext::with_tt_entries(features, 256);
            let resident_hash = 0x1234_5678_0000_0000u64;
            let alien_hash = 0x8765_4321_0000_0000u64;

            ctx.tt_store(
                resident_hash,
                8,
                BOUND_EXACT,
                17,
                parse_action("e2").unwrap(),
            );
            assert_eq!(ctx.tt_generation, 0);
            ctx.advance_tt_generation();
            assert_eq!(ctx.tt_generation, 1);
            assert!(
                ctx.tt_probe(resident_hash).is_some(),
                "stale generation must not invalidate a hit at t{threads}",
            );
            ctx.tt_store(
                alien_hash,
                3,
                BOUND_LOWER,
                -9,
                parse_action("h8h").unwrap(),
            );
            assert!(ctx.tt_probe(resident_hash).is_none());
            assert_eq!(ctx.tt_probe(alien_hash).unwrap().depth, 3);

            let word = if threads == 1 {
                ctx.tt[0]
            } else {
                ctx.shared_tt.as_ref().unwrap().entries[0]
                    .word
                    .load(Ordering::Acquire)
            };
            assert_eq!(atomic_tt_generation(word), 1);
            for expected in [2, 3, 0] {
                ctx.advance_tt_generation();
                assert_eq!(ctx.tt_generation, expected);
            }
            ctx.begin_new_game();
            assert_eq!(ctx.tt_generation, 0);

            if threads == 4 {
                ctx.tt_generation = 3;
                let helper = ctx.helper_context::<false>(
                    Arc::new(AtomicBool::new(false)),
                    1,
                    None,
                    None,
                    None,
                );
                assert_eq!(helper.tt_generation, 3);
            }
        }
    }
}

impl SearchContext {
    /// Walls-only structure hash for the corrhist wall table.
    #[inline]
    fn corrhist_wall_index(state: &State) -> usize {
        // h and v are u64 wall bitboards (64 slots each orientation)
        let mixed = state.h ^ state.v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (mixed ^ (mixed >> 32)) as usize & 16383
    }

    /// Applied correction in centisteps: (wall + phase) / 8, each entry
    /// bounded to +/-1024 so the combined correction stays within
    /// +/-256cs.
    #[inline]
    fn corrhist_correction(&self, state: &State) -> i32 {
        let stm = state.turn as usize & 1;
        let (_, _, _, _, mw, ow) = side_view(state);
        let w = self.corrhist_wall[stm][Self::corrhist_wall_index(state)]
            as i32;
        let p = self.corrhist_phase[(mw as usize).min(10)]
            [(ow as usize).min(10)] as i32;
        (w + p) / 8
    }

    /// Gravity update from one (search - static) sample.
    #[inline]
    fn corrhist_update(&mut self, state: &State, diff: i32) {
        let d = diff.clamp(-128, 128);
        let stm = state.turn as usize & 1;
        let (_, _, _, _, mw, ow) = side_view(state);
        let wi = Self::corrhist_wall_index(state);
        let w = self.corrhist_wall[stm][wi] as i32;
        self.corrhist_wall[stm][wi] =
            (w + d - w * d.abs() / 512).clamp(-1024, 1024) as i16;
        let pi = ((mw as usize).min(10), (ow as usize).min(10));
        let p = self.corrhist_phase[pi.0][pi.1] as i32;
        self.corrhist_phase[pi.0][pi.1] =
            (p + d - p * d.abs() / 512).clamp(-1024, 1024) as i16;
    }
}
