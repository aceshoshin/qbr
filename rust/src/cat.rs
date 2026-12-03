//! CAT-ROOT — root-only corridor-attention bias.
//!
//! Frozen mechanism: `results/cat_root/REGISTRATION.md` (registered
//! 2026-07-20). Once per `genmove` call — never per node — run the corridor
//! decomposition from the INPUT-FAMILY-2 register's reference design over the
//! current wall topology (maximal degree<=2 chains, entrances, goal-relative
//! path membership for both perspectives, entrance control by pawn-distance
//! comparison), then derive a bounded root-move bias applied only to root move
//! ordering. Interior search, eval, TT, pruning, and ordering below root are
//! untouched; the `cat_root` feature flag gates everything and defaults off.
//!
//! Where the registration leaves parameters "TBD by builder + hostile review",
//! this module chooses the SIMPLEST faithful parameterization and flags each
//! choice with a `TBD-BY-BUILDER` comment. Nothing here is tuned; every
//! constant is a first-write value awaiting the registration's own
//! DESIGN-before-official-run step.

use crate::bfs::{distances_to_row, step, Topology};
use crate::clock::Instant;
use crate::movegen::{legal_actions, MoveList};
use crate::state::{slot_col, slot_row, winner, Action, ActionKind, State, CELL_COUNT};

/// Wall-slot count per orientation (8x8 grid of slots).
const SLOT_COUNT: usize = 64;

/// The registration's "single frozen constant set". The DESIGN pass
/// (results/CAT_DESIGN_CARD.md) selected these by pre-stated rules over
/// three zero-game sweeps (results/cat_root/SWEEP{1,2,3}.json); the
/// first-write ordering-only parameterization was measured inert (0/54
/// changed moves at depth 6 — results/CAT_OVERHEAD_CARD.md).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CatParams {
    /// Displacement resistance for the root reorder: holding an earlier
    /// ordinary-ordering slot is worth this many centipawns per slot, so a
    /// CAT bias must exceed `root_order_cp_per_slot * slots_displaced` to
    /// move a root move forward.
    pub root_order_cp_per_slot: i32,
    /// Base squeeze unit in centipawns per corridor-length bucket step.
    pub bias_unit_cp: i32,
    /// Bonus per entrance-control flip toward the mover (entrance seizure).
    pub seizure_cp: i32,
    /// The registration's "penalty mirror": per entrance-control flip away
    /// from the mover. Exact negative mirror of `seizure_cp`.
    pub handoff_cp: i32,
    /// Per-move bias clamp (the registration's "bounded root-move bias").
    pub bias_cap_cp: i32,
    /// Bias application site. The registration's mechanism step 2 registers
    /// TWO sites: "applied ONLY to root move ordering and/or a root-only
    /// eval offset in centipawns". v0 implemented ordering only; the design
    /// sweep measured ordering-only application unable to change a single
    /// depth-6 chosen move on 83 positions at ANY constant scale (0/83 x 16
    /// parameterizations, results/cat_root/SWEEP1.json) because the root's
    /// argmax is order-invariant under full-width search. `true` adds the
    /// bias as a root-only selection offset: the chosen root move maximizes
    /// `raw_score + bias` (mate-range scores exempt), while raw scores keep
    /// feeding TT, windows, and reporting — interior search untouched.
    pub root_eval_offset: bool,
    /// Cap scaling by corridor count (registered TBD: "bias scale, caps,
    /// and bucket edges"): the eval-offset site is active only when the
    /// once-per-genmove decomposition finds at least this many corridor
    /// cells on the board — i.e. the offset cap is 0 below this bucket edge
    /// and `bias_cap_cp` at or above it. 0 = ungated. Iteration-2 measured
    /// the ungated offset flipping 31-47/54 EARLY-GAME chosen moves (squeeze
    /// bias prices corridor CREATION, which corridor-poor openings offer
    /// richly); this gate confines decision influence to boards that already
    /// have substantial corridor structure, which is the CAT hypothesis.
    pub offset_gate_min_corridor_cells: i32,
    /// Reading of the registration's squeeze clause "while keeping own path
    /// corridor-free" (TBD-BY-BUILDER choice 9 in the overhead card).
    /// `false` (first-write GLOBAL): no post-wall own-shortest-path cell may
    /// sit in ANY pre-existing corridor — in wall-dense positions this vetoes
    /// nearly every squeeze, because the mover's path almost always threads
    /// some corridor already. `true` (LOCAL): only the wall's own effect is
    /// judged — the candidate wall must not push an own-path cell to
    /// degree<=2 (the wall-touched-cell test); pre-existing corridors
    /// elsewhere on own path do not veto.
    pub squeeze_own_path_local: bool,
}

/// Frozen constant set: design-pass selection G16-L0 (SWEEP3, rule
/// DESIGN_RULE_3.md). First-write scale constants; the registered offset
/// site is ON, cap-scaled by corridor count (active only at >= 16 corridor
/// cells); squeeze scope stays the first-write GLOBAL reading. Measured at
/// depth 6, threads=1: 1/54 changed chosen moves on the corridor-poor
/// openings set, 7/29 (24%) on the corridor-rich set, self-time median
/// 0.18 ms (0.4% of a 50 ms budget). Expressiveness only — strength is
/// decided by SPRT at the gate, never here.
pub const FROZEN_PARAMS: CatParams = CatParams {
    root_order_cp_per_slot: 8,
    bias_unit_cp: 8,
    seizure_cp: 16,
    handoff_cp: -16,
    bias_cap_cp: 48,
    root_eval_offset: true,
    offset_gate_min_corridor_cells: 16,
    squeeze_own_path_local: false,
};

/// Production: the frozen constants, compiled in. The `cat-design-sweep`
/// cargo feature (default OFF, zero-game design measurement only) allows the
/// sweep harness to override them through `CAT_DESIGN_{R,U,S,C}` environment
/// variables read once per process; absent overrides resolve to the same
/// frozen set, and the feature is never enabled in a shipping build.
#[cfg(not(feature = "cat-design-sweep"))]
#[inline]
pub fn params() -> CatParams {
    FROZEN_PARAMS
}

#[cfg(feature = "cat-design-sweep")]
pub fn params() -> CatParams {
    use std::sync::OnceLock;
    static OVERRIDE: OnceLock<CatParams> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let read = |name: &str, default: i32| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<i32>().ok())
                .unwrap_or(default)
        };
        let seizure = read("CAT_DESIGN_S", FROZEN_PARAMS.seizure_cp);
        CatParams {
            root_order_cp_per_slot: read(
                "CAT_DESIGN_R",
                FROZEN_PARAMS.root_order_cp_per_slot,
            ),
            bias_unit_cp: read("CAT_DESIGN_U", FROZEN_PARAMS.bias_unit_cp),
            seizure_cp: seizure,
            handoff_cp: -seizure,
            bias_cap_cp: read("CAT_DESIGN_C", FROZEN_PARAMS.bias_cap_cp),
            root_eval_offset: read(
                "CAT_DESIGN_O",
                i32::from(FROZEN_PARAMS.root_eval_offset),
            ) != 0,
            offset_gate_min_corridor_cells: read(
                "CAT_DESIGN_G",
                FROZEN_PARAMS.offset_gate_min_corridor_cells,
            ),
            squeeze_own_path_local: read(
                "CAT_DESIGN_L",
                i32::from(FROZEN_PARAMS.squeeze_own_path_local),
            ) != 0,
        }
    })
}

/// Registration default: `LEN_BUCKETS=(1,2,3,5,8)`. Bucket index of a
/// corridor length is the number of edges `<= len`, i.e. 1..=5.
const LEN_BUCKETS: [u16; 5] = [1, 2, 3, 5, 8];

/// Registration default: `EXIT_BUCKETS=(0,1,2)`.
/// TBD-BY-BUILDER: exit-bucket weighting for squeeze bonuses — corridors with
/// 0 or 1 exits (sealed pocket / dead end) weigh double, 2+ exits weigh 1.
/// Simplest monotone use of the registered bucket edges; untuned.
const EXIT_SQUEEZE_MULT: [i32; 3] = [2, 2, 1];

#[inline]
fn len_bucket_index(len: u16) -> i32 {
    LEN_BUCKETS.iter().filter(|&&edge| edge <= len).count() as i32
}

#[inline]
fn exit_bucket_mult(exits: u16) -> i32 {
    EXIT_SQUEEZE_MULT[(exits as usize).min(EXIT_SQUEEZE_MULT.len() - 1)]
}

/// Decomposition and derivation facts for telemetry. All counters describe the
/// single per-`genmove` plan build; nanos split the build into the
/// decomposition proper and the per-root-move bias derivation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CatRootStats {
    pub corridor_count: u64,
    pub corridor_cells: u64,
    pub entrance_count: u64,
    pub biased_moves: u64,
    pub squeeze_events: u64,
    pub seizure_events: u64,
    pub handoff_events: u64,
    pub max_abs_bias: i16,
    pub decomposition_nanos: u128,
    pub derivation_nanos: u128,
}

/// Immutable once-per-`genmove` root plan: a centipawn bias per possible root
/// action, plus the stats above. Helpers share it by `Arc` and never repeat
/// the decomposition.
#[derive(Debug)]
pub struct CatRootPlan {
    pawn_bias: [i16; CELL_COUNT],
    horizontal_bias: [i16; SLOT_COUNT],
    vertical_bias: [i16; SLOT_COUNT],
    stats: CatRootStats,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EntranceControl {
    Mover,
    Opponent,
    /// TBD-BY-BUILDER: exact pawn-distance ties are CONTESTED — neither side
    /// controls the entrance. Simplest faithful reading of "entrance control
    /// by pawn-distance comparison"; a tempo-aware tiebreak is a tuning
    /// question left for the DESIGN review.
    Contested,
}

#[inline]
fn entrance_control(mover_distance: i16, opponent_distance: i16) -> EntranceControl {
    let mover = normalize_unreachable(mover_distance);
    let opponent = normalize_unreachable(opponent_distance);
    match mover.cmp(&opponent) {
        core::cmp::Ordering::Less => EntranceControl::Mover,
        core::cmp::Ordering::Greater => EntranceControl::Opponent,
        core::cmp::Ordering::Equal => EntranceControl::Contested,
    }
}

#[inline]
fn normalize_unreachable(distance: i16) -> i16 {
    if distance < 0 {
        i16::MAX
    } else {
        distance
    }
}

const CARDINALS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];

#[inline]
fn cell_degree(topology: &Topology, cell: u8) -> u8 {
    CARDINALS
        .iter()
        .filter(|&&(dc, dr)| step(topology, cell, dc, dr).is_some())
        .count() as u8
}

/// Scalar single-source BFS over the passability graph. Pawns deliberately
/// never appear, matching the engine's ordinary distance semantics.
/// Unreachable cells stay at -1.
fn bfs_from_cell(topology: &Topology, start: u8) -> [i16; CELL_COUNT] {
    let mut distances = [-1i16; CELL_COUNT];
    let mut queue = [0u8; CELL_COUNT];
    let mut head = 0usize;
    let mut tail = 0usize;
    distances[start as usize] = 0;
    queue[tail] = start;
    tail += 1;
    while head < tail {
        let cell = queue[head];
        head += 1;
        let next_distance = distances[cell as usize] + 1;
        for (dc, dr) in CARDINALS {
            if let Some(neighbor) = step(topology, cell, dc, dr) {
                if distances[neighbor as usize] < 0 {
                    distances[neighbor as usize] = next_distance;
                    queue[tail] = neighbor;
                    tail += 1;
                }
            }
        }
    }
    distances
}

const NO_CORRIDOR: u8 = u8::MAX;

struct Corridor {
    /// Number of cells in the maximal degree<=2 chain.
    len: u16,
    /// Distinct entrance cells (open-edge neighbors outside the chain; such
    /// neighbors necessarily have degree >= 3).
    entrances: Vec<u8>,
    /// Goal-relative shortest-path membership, indexed by player (p0, p1):
    /// true when any chain cell lies on some shortest path of that player.
    on_path: [bool; 2],
}

/// The INPUT-FAMILY-2 reference decomposition over one wall topology.
struct Decomposition {
    corridor_id: [u8; CELL_COUNT],
    corridors: Vec<Corridor>,
    /// Distance from each pawn to every cell, indexed by player.
    dist_from: [[i16; CELL_COUNT]; 2],
    /// Entrance cells of corridors on either player's path, deduplicated —
    /// the set watched for entrance-control flips.
    watched_entrances: Vec<u8>,
    /// Pre-move control of each watched entrance, aligned with
    /// `watched_entrances`.
    watched_control: Vec<EntranceControl>,
}

fn path_membership(
    dist_from: &[i16; CELL_COUNT],
    goal_distances: &crate::bfs::GoalDistances,
    pawn: u8,
) -> [bool; CELL_COUNT] {
    let total = goal_distances.get(pawn);
    let mut member = [false; CELL_COUNT];
    if total < 0 {
        return member;
    }
    for cell in 0..CELL_COUNT as u8 {
        let from = dist_from[cell as usize];
        let to_goal = goal_distances.get(cell);
        member[cell as usize] = from >= 0 && to_goal >= 0 && from + to_goal == total;
    }
    member
}

fn decompose(topology: &Topology, state: &State) -> Decomposition {
    // Distance fields, both perspectives. P0 races to row 8, P1 to row 0.
    let goal_p0 = distances_to_row(topology, 8);
    let goal_p1 = distances_to_row(topology, 0);
    let from_p0 = bfs_from_cell(topology, state.p0);
    let from_p1 = bfs_from_cell(topology, state.p1);
    let path_member = [
        path_membership(&from_p0, &goal_p0, state.p0),
        path_membership(&from_p1, &goal_p1, state.p1),
    ];

    // Maximal degree<=2 chains: connected components of the subgraph induced
    // by degree<=2 cells. TBD-BY-BUILDER: a component containing a cycle is
    // still treated as one corridor — simplest faithful reading of "maximal
    // degree<=2 chains"; on a 9x9 board such cycles are rare degenerates.
    let mut degree = [0u8; CELL_COUNT];
    for cell in 0..CELL_COUNT as u8 {
        degree[cell as usize] = cell_degree(topology, cell);
    }
    let mut corridor_id = [NO_CORRIDOR; CELL_COUNT];
    let mut corridors: Vec<Corridor> = Vec::new();
    for seed in 0..CELL_COUNT as u8 {
        if degree[seed as usize] > 2 || corridor_id[seed as usize] != NO_CORRIDOR {
            continue;
        }
        let id = corridors.len() as u8;
        debug_assert!(id != NO_CORRIDOR);
        let mut stack = vec![seed];
        corridor_id[seed as usize] = id;
        let mut len = 0u16;
        let mut entrances: Vec<u8> = Vec::new();
        let mut on_path = [false; 2];
        while let Some(cell) = stack.pop() {
            len += 1;
            for player in 0..2 {
                on_path[player] |= path_member[player][cell as usize];
            }
            for (dc, dr) in CARDINALS {
                let Some(neighbor) = step(topology, cell, dc, dr) else {
                    continue;
                };
                if degree[neighbor as usize] <= 2 {
                    if corridor_id[neighbor as usize] == NO_CORRIDOR {
                        corridor_id[neighbor as usize] = id;
                        stack.push(neighbor);
                    }
                } else if !entrances.contains(&neighbor) {
                    entrances.push(neighbor);
                }
            }
        }
        corridors.push(Corridor {
            len,
            entrances,
            on_path,
        });
    }

    // Watched entrances: entrances of corridors on either player's path.
    let (mover, opponent) = if state.turn == 0 {
        (&from_p0, &from_p1)
    } else {
        (&from_p1, &from_p0)
    };
    let mut watched_entrances: Vec<u8> = Vec::new();
    let mut watched_control: Vec<EntranceControl> = Vec::new();
    for corridor in &corridors {
        if !(corridor.on_path[0] || corridor.on_path[1]) {
            continue;
        }
        for &entrance in &corridor.entrances {
            if watched_entrances.contains(&entrance) {
                continue;
            }
            watched_entrances.push(entrance);
            watched_control.push(entrance_control(
                mover[entrance as usize],
                opponent[entrance as usize],
            ));
        }
    }

    Decomposition {
        corridor_id,
        corridors,
        dist_from: [from_p0, from_p1],
        watched_entrances,
        watched_control,
    }
}

/// Cells whose open edges the candidate wall removes (up to four).
fn wall_touched_cells(kind: ActionKind, slot: u8) -> [u8; 4] {
    let row = slot_row(slot);
    let col = slot_col(slot);
    let base = row * 9 + col;
    match kind {
        // Horizontal wall at (row, col) blocks the north edges of `base` and
        // `base + 1`, separating them from `base + 9` and `base + 10`.
        ActionKind::Horizontal => [base, base + 1, base + 9, base + 10],
        // Vertical wall blocks the east edges of `base` and `base + 9`,
        // separating them from `base + 1` and `base + 10`.
        ActionKind::Vertical => [base, base + 9, base + 1, base + 10],
        ActionKind::Pawn => unreachable!("pawn actions have no wall slot"),
    }
}

/// Walk the maximal degree<=2 chain containing `seed` on `topology`,
/// returning (chain length in cells, distinct exit-cell count).
fn chain_len_and_exits(topology: &Topology, seed: u8) -> (u16, u16) {
    debug_assert!(cell_degree(topology, seed) <= 2);
    let mut in_chain = [false; CELL_COUNT];
    let mut exits: Vec<u8> = Vec::new();
    let mut stack = vec![seed];
    in_chain[seed as usize] = true;
    let mut len = 0u16;
    while let Some(cell) = stack.pop() {
        len += 1;
        for (dc, dr) in CARDINALS {
            let Some(neighbor) = step(topology, cell, dc, dr) else {
                continue;
            };
            if cell_degree(topology, neighbor) <= 2 {
                if !in_chain[neighbor as usize] {
                    in_chain[neighbor as usize] = true;
                    stack.push(neighbor);
                }
            } else if !exits.contains(&neighbor) {
                exits.push(neighbor);
            }
        }
    }
    (len, exits.len() as u16)
}

impl CatRootPlan {
    /// Build the plan for one public root: run the decomposition once, then
    /// derive every legal root move's bounded bias.
    pub fn for_state(state: &State) -> Self {
        Self::for_state_with_params(state, params())
    }

    fn for_state_with_params(state: &State, params: CatParams) -> Self {
        let mut plan = Self {
            pawn_bias: [0; CELL_COUNT],
            horizontal_bias: [0; SLOT_COUNT],
            vertical_bias: [0; SLOT_COUNT],
            stats: CatRootStats::default(),
        };
        if winner(state) >= 0 {
            return plan;
        }

        let decomposition_started = Instant::now();
        let topology = Topology::from_walls(state.h, state.v);
        let decomposition = decompose(&topology, state);
        plan.stats.corridor_count = decomposition.corridors.len() as u64;
        plan.stats.corridor_cells = decomposition
            .corridor_id
            .iter()
            .filter(|&&id| id != NO_CORRIDOR)
            .count() as u64;
        plan.stats.entrance_count = decomposition.watched_entrances.len() as u64;
        plan.stats.decomposition_nanos = decomposition_started.elapsed().as_nanos();

        let derivation_started = Instant::now();
        let mut legal = MoveList::new();
        legal_actions(state, &mut legal);
        let mover = usize::from(state.turn);
        let opponent = mover ^ 1;
        let mover_pawn = if state.turn == 0 { state.p0 } else { state.p1 };
        let opponent_pawn = if state.turn == 0 { state.p1 } else { state.p0 };
        let mover_goal_row: u8 = if state.turn == 0 { 8 } else { 0 };
        let opponent_goal_row: u8 = if state.turn == 0 { 0 } else { 8 };

        for index in 0..legal.len() {
            let action = legal.get(index);
            let bias = match action.kind {
                ActionKind::Pawn => plan.pawn_move_bias(
                    &topology,
                    &decomposition,
                    &params,
                    opponent,
                    action.pos,
                ),
                ActionKind::Horizontal | ActionKind::Vertical => plan.wall_move_bias(
                    &topology,
                    &decomposition,
                    &params,
                    action.kind,
                    action.pos,
                    mover_pawn,
                    opponent_pawn,
                    mover_goal_row,
                    opponent_goal_row,
                ),
            };
            let bias = bias.clamp(-params.bias_cap_cp, params.bias_cap_cp) as i16;
            if bias != 0 {
                plan.stats.biased_moves += 1;
                if bias.unsigned_abs() > plan.stats.max_abs_bias.unsigned_abs() {
                    plan.stats.max_abs_bias = bias;
                }
            }
            match action.kind {
                ActionKind::Pawn => plan.pawn_bias[action.pos as usize] = bias,
                ActionKind::Horizontal => plan.horizontal_bias[action.pos as usize] = bias,
                ActionKind::Vertical => plan.vertical_bias[action.pos as usize] = bias,
            }
        }
        plan.stats.derivation_nanos = derivation_started.elapsed().as_nanos();
        plan
    }

    /// Entrance seizure / handoff for a pawn move: the mover's distances to
    /// the watched entrances are re-measured from the destination cell; the
    /// opponent's are unchanged (the topology is unchanged).
    fn pawn_move_bias(
        &mut self,
        topology: &Topology,
        decomposition: &Decomposition,
        params: &CatParams,
        opponent: usize,
        destination: u8,
    ) -> i32 {
        if decomposition.watched_entrances.is_empty() {
            return 0;
        }
        let from_destination = bfs_from_cell(topology, destination);
        let mut bias = 0i32;
        for (position, &entrance) in decomposition.watched_entrances.iter().enumerate() {
            let old = decomposition.watched_control[position];
            let new = entrance_control(
                from_destination[entrance as usize],
                decomposition.dist_from[opponent][entrance as usize],
            );
            if new == old {
                continue;
            }
            if new == EntranceControl::Mover {
                self.stats.seizure_events += 1;
                bias += params.seizure_cp;
            } else if old == EntranceControl::Mover {
                self.stats.handoff_events += 1;
                bias += params.handoff_cp;
            }
        }
        bias
    }

    /// Squeeze construction plus entrance seizure / handoff for a wall move.
    /// Post-wall distance fields for both players are recomputed exactly —
    /// entrance-control flips are distance facts, and the faithful reading of
    /// the registration is to measure them, not approximate them. This is the
    /// dominant per-call cost and precisely the quantity this build measures.
    #[allow(clippy::too_many_arguments)]
    fn wall_move_bias(
        &mut self,
        topology: &Topology,
        decomposition: &Decomposition,
        params: &CatParams,
        kind: ActionKind,
        slot: u8,
        mover_pawn: u8,
        opponent_pawn: u8,
        mover_goal_row: u8,
        opponent_goal_row: u8,
    ) -> i32 {
        let new_topology = match kind {
            ActionKind::Horizontal => topology.with_horizontal(slot),
            ActionKind::Vertical => topology.with_vertical(slot),
            ActionKind::Pawn => unreachable!("pawn actions never reach wall bias"),
        };
        let new_from_mover = bfs_from_cell(&new_topology, mover_pawn);
        let new_from_opponent = bfs_from_cell(&new_topology, opponent_pawn);
        let new_goal_mover = distances_to_row(&new_topology, mover_goal_row);
        let new_goal_opponent = distances_to_row(&new_topology, opponent_goal_row);
        let mover_total = new_goal_mover.get(mover_pawn);
        let opponent_total = new_goal_opponent.get(opponent_pawn);

        let mut bias = 0i32;

        // Entrance seizure / handoff, evaluated at the frozen pre-move
        // entrance set. TBD-BY-BUILDER: the entrance set is not re-derived
        // per candidate wall — the decomposition runs once per genmove by
        // registration; only the distances feeding the control comparison are
        // post-move exact.
        for (position, &entrance) in decomposition.watched_entrances.iter().enumerate() {
            let old = decomposition.watched_control[position];
            let new = entrance_control(
                new_from_mover[entrance as usize],
                new_from_opponent[entrance as usize],
            );
            if new == old {
                continue;
            }
            if new == EntranceControl::Mover {
                self.stats.seizure_events += 1;
                bias += params.seizure_cp;
            } else if old == EntranceControl::Mover {
                self.stats.handoff_events += 1;
                bias += params.handoff_cp;
            }
        }

        // Squeeze construction: the wall drops a wall-touched cell to
        // degree<=2 that was not previously corridor, and that cell lies on
        // the opponent's post-wall shortest-path structure.
        let member = |from: &[i16; CELL_COUNT],
                      goal: &crate::bfs::GoalDistances,
                      total: i16,
                      cell: u8| {
            let from = from[cell as usize];
            let to_goal = goal.get(cell);
            total >= 0 && from >= 0 && to_goal >= 0 && from + to_goal == total
        };
        let touched = wall_touched_cells(kind, slot);
        let mut squeeze_seed: Option<u8> = None;
        let mut own_touched_corridor = false;
        for &cell in &touched {
            debug_assert!((cell as usize) < CELL_COUNT);
            if cell_degree(&new_topology, cell) > 2 {
                continue;
            }
            if member(&new_from_mover, &new_goal_mover, mover_total, cell) {
                own_touched_corridor = true;
            }
            if decomposition.corridor_id[cell as usize] == NO_CORRIDOR
                && member(&new_from_opponent, &new_goal_opponent, opponent_total, cell)
                && squeeze_seed.is_none()
            {
                squeeze_seed = Some(cell);
            }
        }
        // "Keeping own path corridor-free" (TBD-BY-BUILDER choice 9, swept in
        // the design pass): the wall itself must never push an own-path cell
        // into a corridor (`own_touched_corridor`). Under the first-write
        // GLOBAL reading, additionally no post-wall own-path cell may sit in
        // pre-existing corridor structure — the design card measured this
        // global veto collapsing squeeze eligibility to near zero on
        // wall-dense boards (the mover's path almost always threads some
        // corridor there), which is one of the two roots of the overhead
        // card's 0/54 inertness. Under the LOCAL reading only the wall's own
        // effect is judged. Either way pre-wall corridor cells are checked
        // against post-wall own membership rather than re-running the full
        // decomposition per candidate wall (the registration allows one
        // decomposition per genmove call).
        let own_path_corridor_free = !own_touched_corridor
            && (params.squeeze_own_path_local
                || (0..CELL_COUNT as u8).all(|cell| {
                    decomposition.corridor_id[cell as usize] == NO_CORRIDOR
                        || !member(&new_from_mover, &new_goal_mover, mover_total, cell)
                }));
        if let Some(seed) = squeeze_seed {
            if own_path_corridor_free {
                let (len, exits) = chain_len_and_exits(&new_topology, seed);
                self.stats.squeeze_events += 1;
                bias += params.bias_unit_cp * len_bucket_index(len) * exit_bucket_mult(exits);
            }
        }
        bias
    }

    /// Centipawn root-ordering bias for one legal root action.
    #[inline]
    pub fn bias(&self, action: Action) -> i16 {
        match action.kind {
            ActionKind::Pawn => self.pawn_bias[action.pos as usize],
            ActionKind::Horizontal => self.horizontal_bias[action.pos as usize],
            ActionKind::Vertical => self.vertical_bias[action.pos as usize],
        }
    }

    #[inline]
    pub fn stats(&self) -> CatRootStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{parse_state, start_state};

    #[test]
    fn start_position_decomposition_is_corner_only_and_unbiased() {
        let state = start_state();
        let topology = Topology::from_walls(0, 0);
        let decomposition = decompose(&topology, &state);
        // Empty board: exactly the four corner cells have degree 2; all other
        // cells have degree 3 or 4. Corners are isolated length-1 chains.
        let corridor_cells = decomposition
            .corridor_id
            .iter()
            .filter(|&&id| id != NO_CORRIDOR)
            .count();
        assert_eq!(corridor_cells, 4);
        assert_eq!(decomposition.corridors.len(), 4);
        for corridor in &decomposition.corridors {
            assert_eq!(corridor.len, 1);
            assert_eq!(corridor.entrances.len(), 2);
            // Corners are never on the central shortest-path structure.
            assert!(!corridor.on_path[0] && !corridor.on_path[1]);
        }
        assert!(decomposition.watched_entrances.is_empty());

        let plan = CatRootPlan::for_state(&state);
        let stats = plan.stats();
        assert_eq!(stats.corridor_count, 4);
        // No watched entrances -> no seizure or handoff is possible; the only
        // biased moves are the symmetric squeeze pair d8h/e8h, each of which
        // hems the opponent's pawn cell e9 into a degree-2 pocket on its own
        // post-wall shortest-path structure while the mover's detour path
        // stays corridor-free. Hand-verified geometry.
        assert_eq!(stats.seizure_events, 0);
        assert_eq!(stats.handoff_events, 0);
        assert_eq!(stats.squeeze_events, 2);
        assert_eq!(stats.biased_moves, 2);
        let d8h = crate::state::parse_action("d8h").unwrap();
        let e8h = crate::state::parse_action("e8h").unwrap();
        assert!(plan.bias(d8h) > 0 && i32::from(plan.bias(d8h)) <= params().bias_cap_cp);
        assert_eq!(plan.bias(d8h), plan.bias(e8h));
        assert_eq!(stats.max_abs_bias, plan.bias(d8h));
    }

    #[test]
    fn hand_built_corridor_has_expected_chain_entrances_and_control() {
        // Vertical wall slot "a4" (row 3, col 0) blocks the east edges of
        // a4/a5 (the a|b boundary at rows 4-5); slot "b4" (row 3, col 1)
        // blocks the east edges of b4/b5 (the b|c boundary). Cells b4 and b5
        // then keep only their north/south edges: a degree-2 chain of length
        // two with entrances b3 (below) and b6 (above).
        let state = parse_state("p0=b2;p1=b8;w0=9;w1=10;h=-;v=a4,b4;t=0").unwrap();
        let topology = Topology::from_walls(state.h, state.v);
        let decomposition = decompose(&topology, &state);
        // Cells b4 (cell 28) and b5 (cell 37) form one chain of length 2.
        let b4 = 3 * 9 + 1;
        let b5 = 4 * 9 + 1;
        let id = decomposition.corridor_id[b4];
        assert_ne!(id, NO_CORRIDOR);
        assert_eq!(decomposition.corridor_id[b5], id);
        let corridor = &decomposition.corridors[id as usize];
        assert_eq!(corridor.len, 2);
        // Entrances: b3 (below) and b6 (above), both degree >= 3.
        let b3 = 2 * 9 + 1;
        let b6 = 5 * 9 + 1;
        assert_eq!(corridor.entrances.len(), 2);
        assert!(corridor.entrances.contains(&(b3 as u8)));
        assert!(corridor.entrances.contains(&(b6 as u8)));
        // The chain sits on the straight b-file path of both players.
        assert!(corridor.on_path[0]);
        assert!(corridor.on_path[1]);
        // Entrance control by pawn-distance comparison: p0 (b2, mover) is 1
        // step from b3; p1 (b8) is 5 steps away -> mover controls b3. The
        // mirror holds at b6.
        let b3_position = decomposition
            .watched_entrances
            .iter()
            .position(|&cell| cell == b3 as u8)
            .expect("b3 watched");
        assert_eq!(
            decomposition.watched_control[b3_position],
            EntranceControl::Mover
        );
        let b6_position = decomposition
            .watched_entrances
            .iter()
            .position(|&cell| cell == b6 as u8)
            .expect("b6 watched");
        assert_eq!(
            decomposition.watched_control[b6_position],
            EntranceControl::Opponent
        );
    }

    #[test]
    fn wall_bearing_position_produces_nonzero_bias() {
        // A mid-game bench-style position with walls: the plan must find
        // corridors and assign at least one nonzero root bias.
        let state = parse_state("p0=c5;p1=g5;w0=5;w1=5;h=b2,d2,f7,h7;v=e4,e5;t=1").unwrap();
        let plan = CatRootPlan::for_state(&state);
        let stats = plan.stats();
        assert!(stats.corridor_count > 0);
        assert!(stats.biased_moves > 0, "expected nonzero bias: {stats:?}");
        assert!(stats.max_abs_bias != 0);
        assert!(stats.decomposition_nanos > 0);
        assert!(stats.derivation_nanos > 0);
    }

    #[test]
    fn bias_lookup_is_bounded_and_zero_for_unbiased_moves() {
        let state = parse_state("p0=e7;p1=e3;w0=3;w1=2;h=c3,e5,g3;v=b6,d4,f6;t=0").unwrap();
        let plan = CatRootPlan::for_state(&state);
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        for index in 0..legal.len() {
            let bias = i32::from(plan.bias(legal.get(index)));
            assert!(bias.abs() <= params().bias_cap_cp);
        }
    }

    #[test]
    fn squeeze_own_path_scope_governs_eligibility_on_wall_dense_boards() {
        // row_fences_p0 from results/cat_root/corridor_probes.json: two
        // staggered horizontal fences make row-4 corridor cells that both
        // players' shortest paths must thread. Under the GLOBAL reading
        // every squeeze is vetoed (the mover's own post-wall path always
        // touches that pre-existing corridor), so no wall move can carry a
        // squeeze bonus; under the LOCAL reading walls that pocket the
        // opponent's path without pushing an own-path cell to degree<=2
        // qualify. This is the eligibility collapse measured in the design
        // card (biased_moves=0 on this position with first-write constants).
        let state =
            parse_state("p0=e1;p1=e9;w0=6;w1=6;h=a3,c3,e3,g3,a4,c4,e4,g4;v=-;t=0").unwrap();

        let global = CatRootPlan::for_state_with_params(
            &state,
            CatParams {
                squeeze_own_path_local: false,
                ..FROZEN_PARAMS
            },
        );
        assert_eq!(global.stats().squeeze_events, 0);

        let local = CatRootPlan::for_state_with_params(
            &state,
            CatParams {
                squeeze_own_path_local: true,
                ..FROZEN_PARAMS
            },
        );
        assert!(
            local.stats().squeeze_events > 0,
            "LOCAL scope must re-enable squeeze eligibility: {:?}",
            local.stats(),
        );
        assert!(local.stats().biased_moves > global.stats().biased_moves);
    }

    #[test]
    fn params_without_override_are_the_frozen_constants() {
        // With the `cat-design-sweep` feature off this is compile-time
        // trivial; with it on and no CAT_DESIGN_* environment variables set,
        // the override path must still resolve to the frozen set.
        assert_eq!(params(), FROZEN_PARAMS);
        assert_eq!(FROZEN_PARAMS.handoff_cp, -FROZEN_PARAMS.seizure_cp);
        assert!(FROZEN_PARAMS.bias_cap_cp > 0);
        assert!(FROZEN_PARAMS.root_order_cp_per_slot > 0);
    }

    #[test]
    fn len_and_exit_buckets_match_registered_edges() {
        assert_eq!(len_bucket_index(1), 1);
        assert_eq!(len_bucket_index(2), 2);
        assert_eq!(len_bucket_index(3), 3);
        assert_eq!(len_bucket_index(4), 3);
        assert_eq!(len_bucket_index(5), 4);
        assert_eq!(len_bucket_index(7), 4);
        assert_eq!(len_bucket_index(8), 5);
        assert_eq!(len_bucket_index(30), 5);
        assert_eq!(exit_bucket_mult(0), 2);
        assert_eq!(exit_bucket_mult(1), 2);
        assert_eq!(exit_bucket_mult(2), 1);
        assert_eq!(exit_bucket_mult(9), 1);
    }
}

