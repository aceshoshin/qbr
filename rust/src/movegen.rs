//! Canonically ordered legal action generation.

use crate::bfs::{
    distance_to_row, distance_to_row_for_wall, route_set_to_row,
    shortest_route_set_to_row_with_distances, step, DistanceQuery, GoalDistances, RouteSet,
    Topology, WallDistanceContext,
};
use crate::state::{winner, walls_left, Action, ActionKind, State};

/// Five pawn destinations are possible in an edge sidestep position, plus all
/// 128 wall placements in a parser-valid position.
pub const MAX_ACTIONS: usize = 133;

const SLOT_COL_0: u64 = 0x0101_0101_0101_0101;
const SLOT_COL_7: u64 = 0x8080_8080_8080_8080;

/// Wall slots which pass the rules' geometric overlap and crossing checks.
/// Route preservation is deliberately separate: callers which need a legal
/// move must still verify both pawns retain a route after placing the wall.
/// Keeping this mask here makes all consumers share move generation's
/// authoritative B.5 geometry.
#[inline]
pub(crate) fn geometrically_available_wall_slots(state: &State) -> (u64, u64) {
    let horizontal = !(state.h
        | state.v
        | ((state.h & !SLOT_COL_7) << 1)
        | ((state.h & !SLOT_COL_0) >> 1));
    let vertical = !(state.h | state.v | (state.v << 8) | (state.v >> 8));
    (horizontal, vertical)
}

pub struct MoveList {
    actions: [Action; MAX_ACTIONS],
    len: usize,
}

impl MoveList {
    pub const fn new() -> Self {
        Self {
            actions: [Action::EMPTY; MAX_ACTIONS],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn get(&self, index: usize) -> Action {
        self.actions[index]
    }

    #[inline]
    pub fn contains(&self, action: Action) -> bool {
        self.actions[..self.len].contains(&action)
    }

    #[inline]
    pub fn pawn_count(&self) -> usize {
        self.actions[..self.len]
            .iter()
            .take_while(|action| action.kind == ActionKind::Pawn)
            .count()
    }

    #[inline]
    fn push(&mut self, action: Action) {
        debug_assert!(self.len < MAX_ACTIONS);
        self.actions[self.len] = action;
        self.len += 1;
    }
}

/// Complete oracle-order move generation: sorted pawn destinations, then H
/// slots 0..63, then V slots 0..63.
pub fn legal_actions(state: &State, out: &mut MoveList) {
    out.clear();
    if winner(state) >= 0 {
        return;
    }

    let topology = Topology::from_walls(state.h, state.v);
    generate_pawn_actions(state, &topology, out);

    if walls_left(state) == 0 {
        return;
    }

    // A wall cannot create a missing route.  This matters for parser-valid,
    // arbitrary batch states as well as avoiding work in ordinary positions.
    let Some(p0_routes) = route_set_to_row(&topology, state.p0, 8) else {
        return;
    };
    let Some(p1_routes) = route_set_to_row(&topology, state.p1, 0) else {
        return;
    };

    append_legal_walls(state, &topology, &p0_routes, &p1_routes, out);
}

/// Deadline-aware search-only counterpart to [`legal_actions`].
///
/// Pawn moves are generated before the first stop poll so an interrupted
/// root search still has a legal fallback. `true` means the list is complete;
/// `false` means `out` contains only the canonical prefix generated before
/// `should_stop` first returned true.
pub(crate) fn legal_actions_until<F>(
    state: &State,
    out: &mut MoveList,
    mut should_stop: F,
) -> bool
where
    F: FnMut() -> bool,
{
    out.clear();
    if winner(state) >= 0 {
        return true;
    }

    let topology = Topology::from_walls(state.h, state.v);
    generate_pawn_actions(state, &topology, out);
    if should_stop() {
        return false;
    }

    if walls_left(state) == 0 {
        return true;
    }

    let Some(p0_routes) = route_set_to_row(&topology, state.p0, 8) else {
        return true;
    };
    if should_stop() {
        return false;
    }
    let Some(p1_routes) = route_set_to_row(&topology, state.p1, 0) else {
        return true;
    };

    append_legal_walls_until(
        state,
        &topology,
        &p0_routes,
        &p1_routes,
        out,
        should_stop,
    )
}

/// Search-only move generation that reuses the ordering topology and distance
/// fields. Public rules entry points retain [`legal_actions`] above.
pub(crate) fn legal_actions_with_distances(
    state: &State,
    topology: &Topology,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    out: &mut MoveList,
    wall_order_keys: &mut [i8; MAX_ACTIONS],
) {
    out.clear();
    if winner(state) >= 0 {
        return;
    }

    generate_pawn_actions(state, topology, out);
    if walls_left(state) == 0 {
        return;
    }

    let Some(p0_routes) =
        shortest_route_set_to_row_with_distances(topology, p0_distances, state.p0, 8)
    else {
        return;
    };
    let Some(p1_routes) =
        shortest_route_set_to_row_with_distances(topology, p1_distances, state.p1, 0)
    else {
        return;
    };
    let distance_context = topology.wall_distance_context();
    let p0_query = DistanceQuery::to_row_8(state.p0);
    let p1_query = DistanceQuery::to_row_0(state.p1);
    append_legal_walls_with_deltas(
        state,
        &distance_context,
        &p0_query,
        &p1_query,
        p0_distances,
        p1_distances,
        &p0_routes,
        &p1_routes,
        out,
        wall_order_keys,
    );
}

/// Interruptible form of [`legal_actions_with_distances`] for timed search.
/// The ordinary rules and fixed-depth paths continue to use the complete
/// generator above.
pub(crate) fn legal_actions_with_distances_until<F>(
    state: &State,
    topology: &Topology,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    out: &mut MoveList,
    wall_order_keys: &mut [i8; MAX_ACTIONS],
    mut should_stop: F,
) -> bool
where
    F: FnMut() -> bool,
{
    out.clear();
    if winner(state) >= 0 {
        return true;
    }

    generate_pawn_actions(state, topology, out);
    if should_stop() {
        return false;
    }
    if walls_left(state) == 0 {
        return true;
    }

    let Some(p0_routes) =
        shortest_route_set_to_row_with_distances(topology, p0_distances, state.p0, 8)
    else {
        return true;
    };
    if should_stop() {
        return false;
    }
    let Some(p1_routes) =
        shortest_route_set_to_row_with_distances(topology, p1_distances, state.p1, 0)
    else {
        return true;
    };

    let distance_context = topology.wall_distance_context();
    let p0_query = DistanceQuery::to_row_8(state.p0);
    let p1_query = DistanceQuery::to_row_0(state.p1);
    append_legal_walls_with_deltas_until(
        state,
        &distance_context,
        &p0_query,
        &p1_query,
        p0_distances,
        p1_distances,
        &p0_routes,
        &p1_routes,
        out,
        wall_order_keys,
        should_stop,
    )
}

fn append_legal_walls(
    state: &State,
    topology: &Topology,
    p0_routes: &RouteSet,
    p1_routes: &RouteSet,
    out: &mut MoveList,
) {
    let completed =
        append_legal_walls_until(state, topology, p0_routes, p1_routes, out, || false);
    debug_assert!(completed);
}

fn append_legal_walls_until<F>(
    state: &State,
    topology: &Topology,
    p0_routes: &RouteSet,
    p1_routes: &RouteSet,
    out: &mut MoveList,
    mut should_stop: F,
) -> bool
where
    F: FnMut() -> bool,
{
    let (mut horizontal, mut vertical) = geometrically_available_wall_slots(state);
    while horizontal != 0 {
        if should_stop() {
            return false;
        }
        let slot = horizontal.trailing_zeros() as u8;
        horizontal &= horizontal - 1;
        let check_p0 = p0_routes.all_touched_by_horizontal(slot);
        let check_p1 = p1_routes.all_touched_by_horizontal(slot);
        if (!check_p0 && !check_p1)
            || routes_valid(
                &topology.with_horizontal(slot),
                state,
                check_p0,
                check_p1,
            )
        {
            out.push(Action {
                kind: ActionKind::Horizontal,
                pos: slot,
            });
        }
    }
    while vertical != 0 {
        if should_stop() {
            return false;
        }
        let slot = vertical.trailing_zeros() as u8;
        vertical &= vertical - 1;
        let check_p0 = p0_routes.all_touched_by_vertical(slot);
        let check_p1 = p1_routes.all_touched_by_vertical(slot);
        if (!check_p0 && !check_p1)
            || routes_valid(
                &topology.with_vertical(slot),
                state,
                check_p0,
                check_p1,
            )
        {
            out.push(Action {
                kind: ActionKind::Vertical,
                pos: slot,
            });
        }
    }
    !should_stop()
}

/// Search-only wall generation. One concrete old shortest route per player is
/// sufficient: a wall that misses it preserves both reachability and the exact
/// old distance; a hit is validated by one BFS whose delta is cached alongside
/// the move for ordering.
fn append_legal_walls_with_deltas(
    state: &State,
    distance_context: &WallDistanceContext,
    p0_query: &DistanceQuery,
    p1_query: &DistanceQuery,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    p0_routes: &RouteSet,
    p1_routes: &RouteSet,
    out: &mut MoveList,
    wall_order_keys: &mut [i8; MAX_ACTIONS],
) {
    let completed = append_legal_walls_with_deltas_until(
        state,
        distance_context,
        p0_query,
        p1_query,
        p0_distances,
        p1_distances,
        p0_routes,
        p1_routes,
        out,
        wall_order_keys,
        || false,
    );
    debug_assert!(completed);
}

fn append_legal_walls_with_deltas_until<F>(
    state: &State,
    distance_context: &WallDistanceContext,
    p0_query: &DistanceQuery,
    p1_query: &DistanceQuery,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    p0_routes: &RouteSet,
    p1_routes: &RouteSet,
    out: &mut MoveList,
    wall_order_keys: &mut [i8; MAX_ACTIONS],
    mut should_stop: F,
) -> bool
where
    F: FnMut() -> bool,
{
    let (mut horizontal, mut vertical) = geometrically_available_wall_slots(state);
    while horizontal != 0 {
        if should_stop() {
            return false;
        }
        let slot = horizontal.trailing_zeros() as u8;
        horizontal &= horizontal - 1;
        let action = Action {
            kind: ActionKind::Horizontal,
            pos: slot,
        };
        let check_p0 = p0_routes.all_touched_by_horizontal(slot);
        let check_p1 = p1_routes.all_touched_by_horizontal(slot);
        let deltas = if check_p0 || check_p1 {
            wall_deltas_if_legal(
                &distance_context.with_horizontal(slot),
                state,
                p0_query,
                p1_query,
                p0_distances,
                p1_distances,
                check_p0,
                check_p1,
            )
        } else {
            Some((0, 0))
        };
        if let Some((p0_delta, p1_delta)) = deltas {
            wall_order_keys[out.len()] = wall_order_key(state, p0_delta, p1_delta);
            out.push(action);
        }
    }

    while vertical != 0 {
        if should_stop() {
            return false;
        }
        let slot = vertical.trailing_zeros() as u8;
        vertical &= vertical - 1;
        let action = Action {
            kind: ActionKind::Vertical,
            pos: slot,
        };
        let check_p0 = p0_routes.all_touched_by_vertical(slot);
        let check_p1 = p1_routes.all_touched_by_vertical(slot);
        let deltas = if check_p0 || check_p1 {
            wall_deltas_if_legal(
                &distance_context.with_vertical(slot),
                state,
                p0_query,
                p1_query,
                p0_distances,
                p1_distances,
                check_p0,
                check_p1,
            )
        } else {
            Some((0, 0))
        };
        if let Some((p0_delta, p1_delta)) = deltas {
            wall_order_keys[out.len()] = wall_order_key(state, p0_delta, p1_delta);
            out.push(action);
        }
    }
    !should_stop()
}

#[inline]
fn wall_order_key(state: &State, p0_delta: u8, p1_delta: u8) -> i8 {
    let key = if state.turn == 0 {
        p1_delta as i16 - p0_delta as i16
    } else {
        p0_delta as i16 - p1_delta as i16
    };
    debug_assert!((-80..=80).contains(&key));
    key as i8
}

#[inline(always)]
fn wall_deltas_if_legal(
    distance_context: &WallDistanceContext,
    state: &State,
    p0_query: &DistanceQuery,
    p1_query: &DistanceQuery,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    check_p0: bool,
    check_p1: bool,
) -> Option<(u8, u8)> {
    match (check_p0, check_p1) {
        (true, true) => wall_deltas_if_legal_mode::<true, true>(
            distance_context,
            state,
            p0_query,
            p1_query,
            p0_distances,
            p1_distances,
        ),
        (true, false) => wall_deltas_if_legal_mode::<true, false>(
            distance_context,
            state,
            p0_query,
            p1_query,
            p0_distances,
            p1_distances,
        ),
        (false, true) => wall_deltas_if_legal_mode::<false, true>(
            distance_context,
            state,
            p0_query,
            p1_query,
            p0_distances,
            p1_distances,
        ),
        (false, false) => Some((0, 0)),
    }
}

#[inline(always)]
fn wall_deltas_if_legal_mode<const CHECK_P0: bool, const CHECK_P1: bool>(
    distance_context: &WallDistanceContext,
    state: &State,
    p0_query: &DistanceQuery,
    p1_query: &DistanceQuery,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
) -> Option<(u8, u8)> {
    let p0_delta = if CHECK_P0 {
        let after = distance_to_row_for_wall(distance_context, p0_query);
        if after < 0 {
            return None;
        }
        let delta = after - p0_distances.get(state.p0);
        debug_assert!((0..=80).contains(&delta));
        delta as u8
    } else {
        0
    };
    let p1_delta = if CHECK_P1 {
        let after = distance_to_row_for_wall(distance_context, p1_query);
        if after < 0 {
            return None;
        }
        let delta = after - p1_distances.get(state.p1);
        debug_assert!((0..=80).contains(&delta));
        delta as u8
    } else {
        0
    };
    Some((p0_delta, p1_delta))
}

#[inline]
fn routes_valid(topology: &Topology, state: &State, check_p0: bool, check_p1: bool) -> bool {
    // Keep Python's `and` evaluation order: only ask player 1 if player 0
    // still has a route.  It has no semantic observable, but saves work.
    (!check_p0 || distance_to_row(topology, state.p0, 8) >= 0)
        && (!check_p1 || distance_to_row(topology, state.p1, 0) >= 0)
}

fn generate_pawn_actions(state: &State, topology: &Topology, out: &mut MoveList) {
    let (me, opponent) = if state.turn == 0 {
        (state.p0, state.p1)
    } else {
        (state.p1, state.p0)
    };
    let mut destinations = 0u128;

    for (dc, dr) in [(0i8, 1i8), (0, -1), (1, 0), (-1, 0)] {
        let Some(target) = step(topology, me, dc, dr) else {
            continue;
        };
        if target != opponent {
            destinations |= 1u128 << target;
            continue;
        }

        if let Some(behind) = step(topology, target, dc, dr) {
            destinations |= 1u128 << behind;
            continue;
        }

        // A blocked or off-board straight jump permits each perpendicular
        // sidestep whose edge out of the opposing pawn is open.
        for (side_c, side_r) in [(dr, dc), (-dr, -dc)] {
            if let Some(side) = step(topology, target, side_c, side_r) {
                destinations |= 1u128 << side;
            }
        }
    }

    while destinations != 0 {
        let cell = destinations.trailing_zeros() as u8;
        destinations &= destinations - 1;
        out.push(Action {
            kind: ActionKind::Pawn,
            pos: cell,
        });
    }
}

/// B.5 geometric conflict logic.  It intentionally does not reject invalid
/// pre-existing wall combinations accepted by the syntax parser.
#[cfg(test)]
pub fn wall_conflicts(state: &State, kind: ActionKind, slot: u8) -> bool {
    let bit = 1u64 << slot;
    let col = slot % 8;
    let row = slot / 8;
    match kind {
        ActionKind::Horizontal => {
            state.v & bit != 0
                || state.h & bit != 0
                || (col > 0 && state.h & (1u64 << (slot - 1)) != 0)
                || (col < 7 && state.h & (1u64 << (slot + 1)) != 0)
        }
        ActionKind::Vertical => {
            state.h & bit != 0
                || state.v & bit != 0
                || (row > 0 && state.v & (1u64 << (slot - 8)) != 0)
                || (row < 7 && state.v & (1u64 << (slot + 8)) != 0)
        }
        ActionKind::Pawn => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        legal_actions, legal_actions_with_distances, wall_conflicts, MoveList, MAX_ACTIONS,
    };
    use crate::bfs::{distance_to_row, distances_to_row, Topology};
    use crate::state::{action_name, parse_state, start_state, winner, ActionKind, State};

    fn pawn_names(state: &State) -> Vec<String> {
        let mut moves = MoveList::new();
        legal_actions(state, &mut moves);
        (0..moves.pawn_count())
            .map(|i| action_name(moves.get(i)))
            .collect()
    }

    #[test]
    fn jump_and_diagonal_rules() {
        let plain = parse_state("p0=e4;p1=e5;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        assert_eq!(pawn_names(&plain), ["e3", "d4", "f4", "e6"]);

        let blocked = parse_state("p0=e4;p1=e5;w0=10;w1=10;h=e5;v=-;t=0").unwrap();
        assert_eq!(pawn_names(&blocked), ["e3", "d4", "f4", "d5", "f5"]);

        let edge = parse_state("p0=e8;p1=e9;w0=10;w1=10;h=-;v=-;t=0").unwrap();
        assert_eq!(pawn_names(&edge), ["e7", "d8", "f8", "d9", "f9"]);
    }

    #[test]
    fn wall_conflict_rules() {
        assert_eq!(crate::state::SLOT_COUNT, 64);
        let state = parse_state("p0=e1;p1=e9;w0=10;w1=10;h=d3;v=e3;t=0").unwrap();
        assert!(wall_conflicts(&state, ActionKind::Horizontal, 2 * 8 + 2)); // c3h next to d3h
        assert!(wall_conflicts(&state, ActionKind::Horizontal, 2 * 8 + 3)); // d3h itself
        assert!(wall_conflicts(&state, ActionKind::Horizontal, 2 * 8 + 4)); // e3v crosses
        assert!(wall_conflicts(&state, ActionKind::Vertical, 2 * 8 + 4)); // e3v itself
        assert!(wall_conflicts(&state, ActionKind::Vertical, 1 * 8 + 4)); // e2v adjacent
        assert!(!wall_conflicts(&state, ActionKind::Vertical, 4 * 8));
    }

    #[test]
    fn distance_seeded_generation_matches_queue_witnesses() {
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut state = start_state();

        for sample in 0..500 {
            if winner(&state) >= 0 {
                state = start_state();
            }
            let topology = Topology::from_walls(state.h, state.v);
            let p0_distances = distances_to_row(&topology, 8);
            let p1_distances = distances_to_row(&topology, 0);
            let mut queue_witnesses = MoveList::new();
            let mut distance_seeded = MoveList::new();
            let mut wall_order_keys = [0i8; MAX_ACTIONS];
            legal_actions(&state, &mut queue_witnesses);
            legal_actions_with_distances(
                &state,
                &topology,
                &p0_distances,
                &p1_distances,
                &mut distance_seeded,
                &mut wall_order_keys,
            );

            assert_eq!(
                distance_seeded.len(),
                queue_witnesses.len(),
                "sample={sample} state={}",
                state.to_canonical_string(),
            );
            for index in 0..queue_witnesses.len() {
                assert_eq!(
                    distance_seeded.get(index),
                    queue_witnesses.get(index),
                    "sample={sample} index={index} state={}",
                    state.to_canonical_string(),
                );
                let action = distance_seeded.get(index);
                let expected = match action.kind {
                    ActionKind::Horizontal => {
                        let after = topology.with_horizontal(action.pos);
                        (
                            distance_to_row(&after, state.p0, 8) - p0_distances.get(state.p0),
                            distance_to_row(&after, state.p1, 0) - p1_distances.get(state.p1),
                        )
                    }
                    ActionKind::Vertical => {
                        let after = topology.with_vertical(action.pos);
                        (
                            distance_to_row(&after, state.p0, 8) - p0_distances.get(state.p0),
                            distance_to_row(&after, state.p1, 0) - p1_distances.get(state.p1),
                        )
                    }
                    ActionKind::Pawn => (0, 0),
                };
                let expected_key = if state.turn == 0 {
                    expected.1 - expected.0
                } else {
                    expected.0 - expected.1
                };
                assert_eq!(
                    wall_order_keys[index] as i16,
                    expected_key,
                    "sample={sample} action={} state={}",
                    action_name(action),
                    state.to_canonical_string(),
                );
            }
            assert!(queue_witnesses.len() > 0);

            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state = state.apply(queue_witnesses.get(seed as usize % queue_witnesses.len()));
        }
    }
}


/// One legal wall slot in the v4 feature sweep with both exact delta legs.
/// `horizontal` distinguishes the H and V slot planes; deltas are the exact
/// shortest-path lengthenings for p0 and p1 if this wall were placed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct V4SweepEntry {
    pub horizontal: bool,
    pub slot: u8,
    pub p0_delta: u8,
    pub p1_delta: u8,
}

/// v4 extraction sweep (feature schema v4, digest 074277c6...4b6c072e):
/// exact (p0_delta, p1_delta) for every geometrically available,
/// path-legal wall slot. Route-touch gated exactly like search movegen —
/// a wall missing every shortest route has exact deltas (0,0). Pawn
/// actions are not generated. The caller applies stock gating; this
/// sweep is a pure function of (state walls, pawns).
pub(crate) fn v4_feature_sweep(
    state: &State,
    topology: &Topology,
    p0_distances: &GoalDistances,
    p1_distances: &GoalDistances,
    out: &mut Vec<V4SweepEntry>,
) {
    out.clear();
    if winner(state) >= 0 {
        return;
    }
    let Some(p0_routes) =
        shortest_route_set_to_row_with_distances(topology, p0_distances, state.p0, 8)
    else {
        return;
    };
    let Some(p1_routes) =
        shortest_route_set_to_row_with_distances(topology, p1_distances, state.p1, 0)
    else {
        return;
    };
    let distance_context = topology.wall_distance_context();
    let p0_query = DistanceQuery::to_row_8(state.p0);
    let p1_query = DistanceQuery::to_row_0(state.p1);
    let (mut horizontal, mut vertical) = geometrically_available_wall_slots(state);
    while horizontal != 0 {
        let slot = horizontal.trailing_zeros() as u8;
        horizontal &= horizontal - 1;
        let check_p0 = p0_routes.all_touched_by_horizontal(slot);
        let check_p1 = p1_routes.all_touched_by_horizontal(slot);
        let deltas = if check_p0 || check_p1 {
            wall_deltas_if_legal(
                &distance_context.with_horizontal(slot),
                state,
                &p0_query,
                &p1_query,
                p0_distances,
                p1_distances,
                check_p0,
                check_p1,
            )
        } else {
            Some((0, 0))
        };
        if let Some((p0_delta, p1_delta)) = deltas {
            out.push(V4SweepEntry {
                horizontal: true,
                slot,
                p0_delta,
                p1_delta,
            });
        }
    }
    while vertical != 0 {
        let slot = vertical.trailing_zeros() as u8;
        vertical &= vertical - 1;
        let check_p0 = p0_routes.all_touched_by_vertical(slot);
        let check_p1 = p1_routes.all_touched_by_vertical(slot);
        let deltas = if check_p0 || check_p1 {
            wall_deltas_if_legal(
                &distance_context.with_vertical(slot),
                state,
                &p0_query,
                &p1_query,
                p0_distances,
                p1_distances,
                check_p0,
                check_p1,
            )
        } else {
            Some((0, 0))
        };
        if let Some((p0_delta, p1_delta)) = deltas {
            out.push(V4SweepEntry {
                horizontal: false,
                slot,
                p0_delta,
                p1_delta,
            });
        }
    }
}
