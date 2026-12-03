//! Board topology and allocation-free breadth-first search.

use crate::state::{cell_col, cell_row, CELL_COUNT};

const HIGH_CELL_MASK: u64 = (1u64 << (CELL_COUNT - 64)) - 1;

/// An 81-cell bitboard split at cell 64 so all hot operations remain native
/// 64-bit shifts and bitwise operations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct CellBits {
    low: u64,
    high: u64,
}

impl CellBits {
    const EMPTY: Self = Self { low: 0, high: 0 };

    #[inline]
    const fn one(cell: u8) -> Self {
        if cell < 64 {
            Self {
                low: 1u64 << cell,
                high: 0,
            }
        } else {
            Self {
                low: 0,
                high: 1u64 << (cell - 64),
            }
        }
    }

    #[inline]
    const fn union(self, other: Self) -> Self {
        Self {
            low: self.low | other.low,
            high: self.high | other.high,
        }
    }

    #[inline]
    fn intersect(self, other: Self) -> Self {
        Self {
            low: self.low & other.low,
            high: self.high & other.high,
        }
    }

    #[inline]
    fn without(self, other: Self) -> Self {
        Self {
            low: self.low & !other.low,
            high: self.high & !other.high,
        }
    }

    #[inline]
    fn intersects(self, other: Self) -> bool {
        (self.low & other.low) | (self.high & other.high) != 0
    }

    #[inline]
    fn contains(self, cell: u8) -> bool {
        self.intersects(Self::one(cell))
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.low | self.high == 0
    }

    #[inline]
    fn shift_left_one(self) -> Self {
        Self {
            low: self.low << 1,
            high: ((self.high << 1) | (self.low >> 63)) & HIGH_CELL_MASK,
        }
    }

    #[inline]
    fn shift_right_one(self) -> Self {
        Self {
            low: (self.low >> 1) | (self.high << 63),
            high: self.high >> 1,
        }
    }

    #[inline]
    fn shift_left_nine(self) -> Self {
        Self {
            low: self.low << 9,
            high: ((self.high << 9) | (self.low >> 55)) & HIGH_CELL_MASK,
        }
    }

    #[inline]
    fn shift_right_nine(self) -> Self {
        Self {
            low: (self.low >> 9) | (self.high << 55),
            high: self.high >> 9,
        }
    }
}

const fn row_masks() -> [CellBits; 9] {
    let mut masks = [CellBits::EMPTY; 9];
    let mut row = 0u8;
    while row < 9 {
        let mut col = 0u8;
        while col < 9 {
            masks[row as usize] = masks[row as usize].union(CellBits::one(row * 9 + col));
            col += 1;
        }
        row += 1;
    }
    masks
}

const fn north_source_mask() -> CellBits {
    let mut mask = CellBits::EMPTY;
    let mut cell = 0u8;
    while cell < 72 {
        mask = mask.union(CellBits::one(cell));
        cell += 1;
    }
    mask
}

const fn east_source_mask() -> CellBits {
    let mut mask = CellBits::EMPTY;
    let mut cell = 0u8;
    while cell < CELL_COUNT as u8 {
        if cell % 9 < 8 {
            mask = mask.union(CellBits::one(cell));
        }
        cell += 1;
    }
    mask
}

const fn horizontal_masks() -> [CellBits; 64] {
    let mut masks = [CellBits::EMPTY; 64];
    let mut slot = 0u8;
    while slot < 64 {
        let cell = (slot / 8) * 9 + slot % 8;
        masks[slot as usize] = CellBits::one(cell).union(CellBits::one(cell + 1));
        slot += 1;
    }
    masks
}

const fn vertical_masks() -> [CellBits; 64] {
    let mut masks = [CellBits::EMPTY; 64];
    let mut slot = 0u8;
    while slot < 64 {
        let cell = (slot / 8) * 9 + slot % 8;
        masks[slot as usize] = CellBits::one(cell).union(CellBits::one(cell + 9));
        slot += 1;
    }
    masks
}

const fn straight_goal_segments(goal_row: u8) -> [CellBits; CELL_COUNT] {
    let mut masks = [CellBits::EMPTY; CELL_COUNT];
    let mut cell = 0u8;
    while cell < CELL_COUNT as u8 {
        let col = cell % 9;
        let row = cell / 9;
        let mut edge_row = if goal_row == 0 { 0 } else { row };
        let end_row = if goal_row == 0 { row } else { 8 };
        while edge_row < end_row {
            masks[cell as usize] = masks[cell as usize].union(CellBits::one(edge_row * 9 + col));
            edge_row += 1;
        }
        cell += 1;
    }
    masks
}

const ROW_MASKS: [CellBits; 9] = row_masks();
const NORTH_SOURCES: CellBits = north_source_mask();
const EAST_SOURCES: CellBits = east_source_mask();
const HORIZONTAL_MASKS: [CellBits; 64] = horizontal_masks();
const VERTICAL_MASKS: [CellBits; 64] = vertical_masks();
const STRAIGHT_TO_ROW_0: [CellBits; CELL_COUNT] = straight_goal_segments(0);
const STRAIGHT_TO_ROW_8: [CellBits; CELL_COUNT] = straight_goal_segments(8);

/// Blocked north/south and east/west board edges. Both masks use the source
/// cell coordinate: `9*r+c` is the lower or left endpoint of the edge.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Topology {
    ud: CellBits,
    lr: CellBits,
}

#[derive(Clone, Copy)]
struct OpenMoves {
    north: CellBits,
    east: CellBits,
}

/// Precomputed open-edge masks for evaluating many sibling wall topologies.
/// A candidate wall removes only two edges from these masks, avoiding a full
/// complement/re-derivation for every exact distance check.
#[derive(Clone, Copy)]
pub(crate) struct WallDistanceContext {
    moves: OpenMoves,
    ud: CellBits,
}

/// Start/goal constants reused by every sibling wall check for one pawn.
#[derive(Clone, Copy)]
pub(crate) struct DistanceQuery {
    start: CellBits,
    goal: CellBits,
    straight_segment: CellBits,
    straight_distance: i16,
}

impl OpenMoves {
    #[inline]
    fn expand(self, frontier: CellBits) -> CellBits {
        frontier
            .intersect(self.north)
            .shift_left_nine()
            .union(frontier.shift_right_nine().intersect(self.north))
            .union(frontier.intersect(self.east).shift_left_one())
            .union(frontier.shift_right_one().intersect(self.east))
    }
}

impl Topology {
    pub fn from_walls(h: u64, v: u64) -> Self {
        let mut topology = Self::default();
        let mut horizontal = h;
        while horizontal != 0 {
            let slot = horizontal.trailing_zeros() as u8;
            horizontal &= horizontal - 1;
            topology.ud = topology.ud.union(horizontal_mask(slot));
        }
        let mut vertical = v;
        while vertical != 0 {
            let slot = vertical.trailing_zeros() as u8;
            vertical &= vertical - 1;
            topology.lr = topology.lr.union(vertical_mask(slot));
        }
        topology
    }

    #[inline]
    pub fn with_horizontal(mut self, slot: u8) -> Self {
        self.ud = self.ud.union(horizontal_mask(slot));
        self
    }

    #[inline]
    pub fn with_vertical(mut self, slot: u8) -> Self {
        self.lr = self.lr.union(vertical_mask(slot));
        self
    }

    #[inline]
    fn with_blocked_edges(mut self, ud: CellBits, lr: CellBits) -> Self {
        self.ud = self.ud.union(ud);
        self.lr = self.lr.union(lr);
        self
    }

    #[inline]
    fn open_moves(&self) -> OpenMoves {
        OpenMoves {
            north: NORTH_SOURCES.without(self.ud),
            east: EAST_SOURCES.without(self.lr),
        }
    }

    #[inline]
    pub(crate) fn wall_distance_context(&self) -> WallDistanceContext {
        WallDistanceContext {
            moves: self.open_moves(),
            ud: self.ud,
        }
    }

    #[inline]
    fn north_open(&self, lower: u8) -> bool {
        !self.ud.contains(lower)
    }

    #[inline]
    fn east_open(&self, left: u8) -> bool {
        !self.lr.contains(left)
    }
}

impl WallDistanceContext {
    #[inline]
    pub(crate) fn with_horizontal(mut self, slot: u8) -> Self {
        let blocked = horizontal_mask(slot);
        self.moves.north = self.moves.north.without(blocked);
        self.ud = self.ud.union(blocked);
        self
    }

    #[inline]
    pub(crate) fn with_vertical(mut self, slot: u8) -> Self {
        self.moves.east = self.moves.east.without(vertical_mask(slot));
        self
    }
}

impl DistanceQuery {
    #[inline]
    pub(crate) fn to_row_0(start: u8) -> Self {
        debug_assert!((start as usize) < CELL_COUNT);
        Self {
            start: CellBits::one(start),
            goal: ROW_MASKS[0],
            straight_segment: STRAIGHT_TO_ROW_0[start as usize],
            straight_distance: cell_row(start) as i16,
        }
    }

    #[inline]
    pub(crate) fn to_row_8(start: u8) -> Self {
        debug_assert!((start as usize) < CELL_COUNT);
        Self {
            start: CellBits::one(start),
            goal: ROW_MASKS[8],
            straight_segment: STRAIGHT_TO_ROW_8[start as usize],
            straight_distance: (8 - cell_row(start)) as i16,
        }
    }
}

#[inline]
fn horizontal_mask(slot: u8) -> CellBits {
    HORIZONTAL_MASKS[slot as usize]
}

#[inline]
fn vertical_mask(slot: u8) -> CellBits {
    VERTICAL_MASKS[slot as usize]
}

/// Exact distances from every cell to a goal row. Test builds also retain the
/// topology for direct checks of the former global-tight predicate.
#[derive(Clone, Copy, Debug)]
pub struct GoalDistances {
    distances: [i16; CELL_COUNT],
    #[cfg(test)]
    topology: Topology,
}

/// Wall slots touching open tight edges on at least one shortest route from a
/// pawn to its goal row.
#[derive(Clone, Copy, Debug, Default)]
pub struct PawnShortestEdges {
    h_touch: u64,
    v_touch: u64,
}

impl GoalDistances {
    #[inline]
    pub fn get(&self, cell: u8) -> i16 {
        self.distances[cell as usize]
    }

    /// Whether either of a horizontal wall's two newly blocked edges is an
    /// open edge whose endpoint distances differ by exactly one.
    #[cfg(test)]
    #[inline]
    pub fn horizontal_wall_touches_tight_edge(&self, slot: u8) -> bool {
        let edge = (slot / 8) * 9 + slot % 8;
        (self.topology.north_open(edge) && self.edge_is_tight(edge, edge + 9))
            || (self.topology.north_open(edge + 1) && self.edge_is_tight(edge + 1, edge + 10))
    }

    /// Whether either of a vertical wall's two newly blocked edges is an open
    /// edge whose endpoint distances differ by exactly one.
    #[cfg(test)]
    #[inline]
    pub fn vertical_wall_touches_tight_edge(&self, slot: u8) -> bool {
        let edge = (slot / 8) * 9 + slot % 8;
        (self.topology.east_open(edge) && self.edge_is_tight(edge, edge + 1))
            || (self.topology.east_open(edge + 9) && self.edge_is_tight(edge + 9, edge + 10))
    }

    #[cfg(test)]
    #[inline]
    fn edge_is_tight(&self, first: u8, second: u8) -> bool {
        self.get(first).abs_diff(self.get(second)) == 1
    }

    /// Finds the union of edges on all shortest `start`-to-goal routes.
    ///
    /// Starting at the pawn, this traverses every open edge that decreases the
    /// goal distance by one. Distances strictly decrease, so the traversal is
    /// a DAG. Every marked edge has a shortest prefix from `start` and a
    /// shortest suffix to the goal; conversely every shortest route follows
    /// only such edges and is therefore visited.
    pub fn pawn_shortest_edges(&self, topology: &Topology, start: u8) -> PawnShortestEdges {
        let mut result = PawnShortestEdges::default();
        if self.get(start) <= 0 {
            return result;
        }

        let mut seen = 1u128 << start;
        let mut queue = [0u8; CELL_COUNT];
        queue[0] = start;
        let mut head = 0usize;
        let mut tail = 1usize;

        while head < tail {
            let current = queue[head];
            head += 1;
            let distance = self.get(current);
            if distance <= 0 {
                continue;
            }
            let next_distance = distance - 1;
            let col = cell_col(current);
            let row = cell_row(current);

            if row < 8
                && topology.north_open(current)
                && self.get(current + 9) == next_distance
            {
                result.h_touch |= ud_edge_wall_touches(current);
                add_dag_cell(current + 9, &mut seen, &mut queue, &mut tail);
            }
            if row > 0
                && topology.north_open(current - 9)
                && self.get(current - 9) == next_distance
            {
                result.h_touch |= ud_edge_wall_touches(current - 9);
                add_dag_cell(current - 9, &mut seen, &mut queue, &mut tail);
            }
            if col < 8
                && topology.east_open(current)
                && self.get(current + 1) == next_distance
            {
                result.v_touch |= lr_edge_wall_touches(current);
                add_dag_cell(current + 1, &mut seen, &mut queue, &mut tail);
            }
            if col > 0
                && topology.east_open(current - 1)
                && self.get(current - 1) == next_distance
            {
                result.v_touch |= lr_edge_wall_touches(current - 1);
                add_dag_cell(current - 1, &mut seen, &mut queue, &mut tail);
            }
        }
        result
    }

    /// Returns the wall-slot touch masks for a unique shortest route.
    ///
    /// This walks the already-computed, strictly distance-decreasing DAG and
    /// therefore performs no BFS or wall-legality scan.  More than one open
    /// decreasing successor at any step proves that the shortest route is not
    /// unique; a missing successor means the stored field has no route from
    /// `start`.  A pawn already on its goal row has the unique empty route.
    pub fn unique_pawn_shortest_edges(
        &self,
        topology: &Topology,
        start: u8,
    ) -> Option<PawnShortestEdges> {
        let mut result = PawnShortestEdges::default();
        let mut current = start;
        let mut distance = self.get(current);
        if distance < 0 {
            return None;
        }

        while distance > 0 {
            let next_distance = distance - 1;
            let col = cell_col(current);
            let row = cell_row(current);
            let mut successor = u8::MAX;
            let mut successor_count = 0u8;
            let mut h_touch = 0u64;
            let mut v_touch = 0u64;

            if row < 8
                && topology.north_open(current)
                && self.get(current + 9) == next_distance
            {
                successor = current + 9;
                successor_count += 1;
                h_touch = ud_edge_wall_touches(current);
            }
            if row > 0
                && topology.north_open(current - 9)
                && self.get(current - 9) == next_distance
            {
                successor = current - 9;
                successor_count += 1;
                h_touch = ud_edge_wall_touches(current - 9);
            }
            if col < 8
                && topology.east_open(current)
                && self.get(current + 1) == next_distance
            {
                successor = current + 1;
                successor_count += 1;
                v_touch = lr_edge_wall_touches(current);
            }
            if col > 0
                && topology.east_open(current - 1)
                && self.get(current - 1) == next_distance
            {
                successor = current - 1;
                successor_count += 1;
                v_touch = lr_edge_wall_touches(current - 1);
            }

            if successor_count != 1 {
                return None;
            }
            result.h_touch |= h_touch;
            result.v_touch |= v_touch;
            current = successor;
            distance = next_distance;
        }
        Some(result)
    }
}

impl PawnShortestEdges {
    #[inline]
    pub fn horizontal_wall_touches_edge(&self, slot: u8) -> bool {
        self.h_touch & (1u64 << slot) != 0
    }

    #[inline]
    pub fn vertical_wall_touches_edge(&self, slot: u8) -> bool {
        self.v_touch & (1u64 << slot) != 0
    }

    #[inline]
    pub fn horizontal_wall_touch_mask(&self) -> u64 {
        self.h_touch
    }

    #[inline]
    pub fn vertical_wall_touch_mask(&self) -> u64 {
        self.v_touch
    }
}

/// Count unique open edges in the DAG of all shortest routes from `start`.
///
/// Each edge is encountered once, from its higher-distance endpoint.  This is
/// also the binding NNUE "tight-edge count" used by the Python dataset encoder.
pub fn shortest_route_edge_count(
    topology: &Topology,
    distances: &GoalDistances,
    start: u8,
) -> u16 {
    if distances.get(start) <= 0 {
        return 0;
    }
    let mut seen = 1u128 << start;
    let mut queue = [0u8; CELL_COUNT];
    queue[0] = start;
    let mut head = 0usize;
    let mut tail = 1usize;
    let mut edges = 0u16;

    while head < tail {
        let current = queue[head];
        head += 1;
        let next_distance = distances.get(current) - 1;
        if next_distance < 0 {
            continue;
        }
        for (dc, dr) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
            let Some(next) = step(topology, current, dc, dr) else {
                continue;
            };
            if distances.get(next) != next_distance {
                continue;
            }
            edges += 1;
            let bit = 1u128 << next;
            if seen & bit == 0 {
                seen |= bit;
                queue[tail] = next;
                tail += 1;
            }
        }
    }
    edges
}

#[inline]
fn add_dag_cell(cell: u8, seen: &mut u128, queue: &mut [u8; CELL_COUNT], tail: &mut usize) {
    let bit = 1u128 << cell;
    if *seen & bit == 0 {
        *seen |= bit;
        queue[*tail] = cell;
        *tail += 1;
    }
}

/// Computes the topology-only distance from every cell to `goal_row`.
///
/// The board graph is undirected, so a multi-source BFS beginning with all
/// nine goal cells produces exactly the same value for any start cell as
/// [`distance_to_row`]. Test builds retain the topology so tight-edge checks
/// can inspect a specific wall lazily; production ordering uses the stricter
/// pawn-shortest slot masks instead.
pub fn distances_to_row(topology: &Topology, goal_row: u8) -> GoalDistances {
    debug_assert!(goal_row < 9);
    let mut distances = [-1i16; CELL_COUNT];
    let moves = topology.open_moves();
    let mut frontier = ROW_MASKS[goal_row as usize];
    let mut seen = frontier;
    let mut distance = 0i16;

    while !frontier.is_empty() {
        set_frontier_distances(frontier, distance, &mut distances);
        let next = moves.expand(frontier).without(seen);

        seen = seen.union(next);
        frontier = next;
        distance += 1;
    }

    GoalDistances {
        distances,
        #[cfg(test)]
        topology: *topology,
    }
}

#[inline]
fn set_frontier_distances(
    frontier: CellBits,
    distance: i16,
    distances: &mut [i16; CELL_COUNT],
) {
    let mut low = frontier.low;
    while low != 0 {
        let cell = low.trailing_zeros() as usize;
        low &= low - 1;
        distances[cell] = distance;
    }
    let mut high = frontier.high;
    while high != 0 {
        let cell = 64 + high.trailing_zeros() as usize;
        high &= high - 1;
        distances[cell] = distance;
    }
}

/// Returns the reachable neighbour in the requested cardinal direction, or
/// `None` when it is off-board or blocked.  `(dc, dr)` is one of the four
/// cardinal unit vectors.
#[inline]
pub fn step(topology: &Topology, from: u8, dc: i8, dr: i8) -> Option<u8> {
    let col = cell_col(from);
    let row = cell_row(from);
    match (dc, dr) {
        (0, 1) if row < 8 && topology.north_open(from) => Some(from + 9),
        (0, -1) if row > 0 && topology.north_open(from - 9) => Some(from - 9),
        (1, 0) if col < 8 && topology.east_open(from) => Some(from + 1),
        (-1, 0) if col > 0 && topology.east_open(from - 1) => Some(from - 1),
        _ => None,
    }
}

/// The ordinary topology-only distance from `start` to any cell in `goal_row`.
/// Pawns deliberately never appear in this search.
#[inline]
fn distance_from_frontier(
    moves: OpenMoves,
    goal: CellBits,
    mut frontier: CellBits,
    mut seen: CellBits,
    mut distance: i16,
) -> i16 {
    while !frontier.is_empty() {
        if frontier.intersects(goal) {
            return distance;
        }
        frontier = moves.expand(frontier).without(seen);
        seen = seen.union(frontier);
        distance += 1;
    }
    -1
}

pub fn distance_to_row(topology: &Topology, start: u8, goal_row: u8) -> i16 {
    debug_assert!((start as usize) < CELL_COUNT);
    debug_assert!(goal_row < 9);
    let straight_segment = match goal_row {
        0 => Some(STRAIGHT_TO_ROW_0[start as usize]),
        8 => Some(STRAIGHT_TO_ROW_8[start as usize]),
        _ => None,
    };
    if straight_segment.is_some_and(|segment| !topology.ud.intersects(segment)) {
        return cell_row(start).abs_diff(goal_row) as i16;
    }
    let moves = topology.open_moves();
    let goal = ROW_MASKS[goal_row as usize];
    let frontier = CellBits::one(start);
    distance_from_frontier(moves, goal, frontier, frontier, 0)
}

/// Compute both players' ordinary topology distances together: P0 to row 8
/// and P1 to row 0. The two searches share the open-edge masks and advance in
/// one loop while retaining independent frontier, seen, and distance state.
pub fn pawn_goal_distances(topology: &Topology, p0: u8, p1: u8) -> (i16, i16) {
    debug_assert!((p0 as usize) < CELL_COUNT);
    debug_assert!((p1 as usize) < CELL_COUNT);

    let p0_straight = !topology
        .ud
        .intersects(STRAIGHT_TO_ROW_8[p0 as usize]);
    let p1_straight = !topology
        .ud
        .intersects(STRAIGHT_TO_ROW_0[p1 as usize]);
    let p0_direct = cell_row(p0).abs_diff(8) as i16;
    let p1_direct = cell_row(p1) as i16;
    if p0_straight && p1_straight {
        return (p0_direct, p1_direct);
    }

    let moves = topology.open_moves();
    if p0_straight {
        let frontier = CellBits::one(p1);
        return (
            p0_direct,
            distance_from_frontier(moves, ROW_MASKS[0], frontier, frontier, 0),
        );
    }
    if p1_straight {
        let frontier = CellBits::one(p0);
        return (
            distance_from_frontier(moves, ROW_MASKS[8], frontier, frontier, 0),
            p1_direct,
        );
    }

    let mut p0_frontier = CellBits::one(p0);
    let mut p1_frontier = CellBits::one(p1);
    let mut p0_seen = p0_frontier;
    let mut p1_seen = p1_frontier;
    let mut distance = 0i16;
    loop {
        let p0_hit = p0_frontier.intersects(ROW_MASKS[8]);
        let p1_hit = p1_frontier.intersects(ROW_MASKS[0]);
        if p0_hit || p1_hit {
            return match (p0_hit, p1_hit) {
                (true, true) => (distance, distance),
                (true, false) => (
                    distance,
                    distance_from_frontier(
                        moves,
                        ROW_MASKS[0],
                        p1_frontier,
                        p1_seen,
                        distance,
                    ),
                ),
                (false, true) => (
                    distance_from_frontier(
                        moves,
                        ROW_MASKS[8],
                        p0_frontier,
                        p0_seen,
                        distance,
                    ),
                    distance,
                ),
                (false, false) => unreachable!(),
            };
        }

        let p0_empty = p0_frontier.is_empty();
        let p1_empty = p1_frontier.is_empty();
        if p0_empty || p1_empty {
            return match (p0_empty, p1_empty) {
                (true, true) => (-1, -1),
                (true, false) => (
                    -1,
                    distance_from_frontier(
                        moves,
                        ROW_MASKS[0],
                        p1_frontier,
                        p1_seen,
                        distance,
                    ),
                ),
                (false, true) => (
                    distance_from_frontier(
                        moves,
                        ROW_MASKS[8],
                        p0_frontier,
                        p0_seen,
                        distance,
                    ),
                    -1,
                ),
                (false, false) => unreachable!(),
            };
        }

        p0_frontier = moves.expand(p0_frontier).without(p0_seen);
        p1_frontier = moves.expand(p1_frontier).without(p1_seen);
        p0_seen = p0_seen.union(p0_frontier);
        p1_seen = p1_seen.union(p1_frontier);
        distance += 1;
    }
}

/// Exact distance using node-level open-edge masks and pawn query constants.
pub(crate) fn distance_to_row_for_wall(
    context: &WallDistanceContext,
    query: &DistanceQuery,
) -> i16 {
    if !context.ud.intersects(query.straight_segment) {
        return query.straight_distance;
    }
    let mut frontier = query.start;
    let mut seen = frontier;
    let mut distance = 0i16;

    while !frontier.is_empty() {
        if frontier.intersects(query.goal) {
            return distance;
        }
        frontier = context.moves.expand(frontier).without(seen);
        seen = seen.union(frontier);
        distance += 1;
    }
    -1
}

/// A concrete shortest route to a goal row, plus the wall slots that touch it.
///
/// `cells` contains every cell on the route, including `start` and the first
/// reached goal-row cell.  `h_rank` and `v_rank` contain the earliest route
/// edge (numbered from `start` at zero) touched by each horizontal or vertical
/// wall slot, respectively; `-1` means the slot does not touch this route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortestPath {
    pub distance: i16,
    pub cells: u128,
    pub h_rank: [i16; 64],
    pub v_rank: [i16; 64],
}

/// Finds one shortest route from `start` to any cell in `goal_row`.
///
/// This deliberately preserves the canonical north, south, east, west queue
/// expansion order, so ties select the same first-reached goal cell.
pub fn shortest_path_to_row(
    topology: &Topology,
    start: u8,
    goal_row: u8,
) -> Option<ShortestPath> {
    let mut seen = 1u128 << start;
    let mut parent = [u8::MAX; CELL_COUNT];
    let mut queue = [0u8; CELL_COUNT];
    parent[start as usize] = start;
    queue[0] = start;
    let mut head = 0usize;
    let mut tail = 1usize;
    let mut distance = 0i16;

    while head < tail {
        let level_end = tail;
        while head < level_end {
            let current = queue[head];
            head += 1;
            if cell_row(current) == goal_row {
                return Some(reconstruct_shortest_path(&parent, start, current, distance));
            }

            let col = cell_col(current);
            let row = cell_row(current);

            if row < 8 && topology.north_open(current) {
                discover_route(
                    current + 9,
                    current,
                    &mut seen,
                    &mut parent,
                    &mut queue,
                    &mut tail,
                );
            }
            if row > 0 && topology.north_open(current - 9) {
                discover_route(
                    current - 9,
                    current,
                    &mut seen,
                    &mut parent,
                    &mut queue,
                    &mut tail,
                );
            }
            if col < 8 && topology.east_open(current) {
                discover_route(
                    current + 1,
                    current,
                    &mut seen,
                    &mut parent,
                    &mut queue,
                    &mut tail,
                );
            }
            if col > 0 && topology.east_open(current - 1) {
                discover_route(
                    current - 1,
                    current,
                    &mut seen,
                    &mut parent,
                    &mut queue,
                    &mut tail,
                );
            }
        }
        distance += 1;
    }
    None
}

/// One concrete route, represented both by its board edges and by the wall
/// slots that would touch those edges.
#[derive(Clone, Copy, Default)]
struct RouteWitness {
    ud: CellBits,
    lr: CellBits,
    h_touch: u64,
    v_touch: u64,
}

/// The intersection of wall slots touching up to three pairwise edge-disjoint
/// witness routes. A candidate wall needs a BFS check only if its slot occurs
/// in the intersection: any untouched route is a direct proof that the route
/// still exists. With three witnesses, a wall's two distinct blocked edges can
/// never touch all of them.
#[derive(Clone, Copy)]
pub struct RouteSet {
    all_h_touch: u64,
    all_v_touch: u64,
}

impl RouteSet {
    #[inline]
    pub fn all_touched_by_horizontal(&self, slot: u8) -> bool {
        self.all_h_touch & (1u64 << slot) != 0
    }

    #[inline]
    pub fn all_touched_by_vertical(&self, slot: u8) -> bool {
        self.all_v_touch & (1u64 << slot) != 0
    }

    #[inline]
    pub(crate) fn all_horizontal_touch_mask(&self) -> u64 {
        self.all_h_touch
    }

    #[inline]
    pub(crate) fn all_vertical_touch_mask(&self) -> u64 {
        self.all_v_touch
    }
}

/// Finds one route, then up to two additional routes with all earlier route
/// edges temporarily blocked.  Failing to find a second or third route is not
/// a correctness failure; it merely leaves a smaller witness set and more
/// candidate walls to validate with the normal BFS.
pub fn route_set_to_row(topology: &Topology, start: u8, goal_row: u8) -> Option<RouteSet> {
    let first = route_witness_to_row(topology, start, goal_row)?;
    Some(route_set_from_first(topology, start, goal_row, first))
}

/// Builds the touch mask for one concrete shortest route using an existing
/// goal-distance field. Search ordering can use this stronger contract than
/// ordinary move generation: a wall missing this route is both legal and has
/// exact distance delta zero; a wall touching it is checked once by the exact
/// distance BFS and that result is reused for ordering.
pub fn shortest_route_set_to_row_with_distances(
    topology: &Topology,
    distances: &GoalDistances,
    start: u8,
    goal_row: u8,
) -> Option<RouteSet> {
    let route = route_witness_from_distances(topology, distances, start, goal_row)?;
    Some(RouteSet {
        all_h_touch: route.h_touch,
        all_v_touch: route.v_touch,
    })
}

fn route_set_from_first(
    topology: &Topology,
    start: u8,
    goal_row: u8,
    first: RouteWitness,
) -> RouteSet {
    let mut result = RouteSet {
        all_h_touch: first.h_touch,
        all_v_touch: first.v_touch,
    };
    if cell_row(start) == goal_row {
        return result;
    }

    let mut used_ud = first.ud;
    let mut used_lr = first.lr;
    for _ in 1..3 {
        let restricted = topology.with_blocked_edges(used_ud, used_lr);
        let Some(witness) = route_witness_to_row(&restricted, start, goal_row) else {
            break;
        };
        used_ud = used_ud.union(witness.ud);
        used_lr = used_lr.union(witness.lr);
        result.all_h_touch &= witness.h_touch;
        result.all_v_touch &= witness.v_touch;
    }
    result
}

/// Follows the first open N/S/E/W edge that lowers the exact goal distance.
/// The distance strictly decreases, so this constructs a shortest route with
/// no queue, parent array, or visited set.
fn route_witness_from_distances(
    topology: &Topology,
    distances: &GoalDistances,
    start: u8,
    goal_row: u8,
) -> Option<RouteWitness> {
    let mut witness = RouteWitness::default();
    let mut current = start;
    let mut distance = distances.get(current);
    if distance < 0 {
        return None;
    }

    while cell_row(current) != goal_row {
        if distance <= 0 {
            return None;
        }
        let next_distance = distance - 1;
        let col = cell_col(current);
        let row = cell_row(current);

        if row < 8
            && topology.north_open(current)
            && distances.get(current + 9) == next_distance
        {
            add_ud_witness_edge(&mut witness, current);
            current += 9;
        } else if row > 0
            && topology.north_open(current - 9)
            && distances.get(current - 9) == next_distance
        {
            current -= 9;
            add_ud_witness_edge(&mut witness, current);
        } else if col < 8
            && topology.east_open(current)
            && distances.get(current + 1) == next_distance
        {
            add_lr_witness_edge(&mut witness, current);
            current += 1;
        } else if col > 0
            && topology.east_open(current - 1)
            && distances.get(current - 1) == next_distance
        {
            current -= 1;
            add_lr_witness_edge(&mut witness, current);
        } else {
            return None;
        }
        distance = next_distance;
    }
    Some(witness)
}

fn route_witness_to_row(topology: &Topology, start: u8, goal_row: u8) -> Option<RouteWitness> {
    let mut seen = 1u128 << start;
    let mut parent = [u8::MAX; CELL_COUNT];
    let mut queue = [0u8; CELL_COUNT];
    parent[start as usize] = start;
    queue[0] = start;
    let mut head = 0usize;
    let mut tail = 1usize;

    while head < tail {
        let current = queue[head];
        head += 1;
        if cell_row(current) == goal_row {
            return Some(reconstruct_witness(&parent, start, current));
        }

        let col = cell_col(current);
        let row = cell_row(current);
        if row < 8 && topology.north_open(current) {
            discover_route(
                current + 9,
                current,
                &mut seen,
                &mut parent,
                &mut queue,
                &mut tail,
            );
        }
        if row > 0 && topology.north_open(current - 9) {
            discover_route(
                current - 9,
                current,
                &mut seen,
                &mut parent,
                &mut queue,
                &mut tail,
            );
        }
        if col < 8 && topology.east_open(current) {
            discover_route(
                current + 1,
                current,
                &mut seen,
                &mut parent,
                &mut queue,
                &mut tail,
            );
        }
        if col > 0 && topology.east_open(current - 1) {
            discover_route(
                current - 1,
                current,
                &mut seen,
                &mut parent,
                &mut queue,
                &mut tail,
            );
        }
    }
    None
}

#[inline]
fn discover_route(
    next: u8,
    previous: u8,
    seen: &mut u128,
    parent: &mut [u8; CELL_COUNT],
    queue: &mut [u8; CELL_COUNT],
    tail: &mut usize,
) {
    let bit = 1u128 << next;
    if *seen & bit == 0 {
        *seen |= bit;
        parent[next as usize] = previous;
        queue[*tail] = next;
        *tail += 1;
    }
}

fn reconstruct_witness(parent: &[u8; CELL_COUNT], start: u8, mut current: u8) -> RouteWitness {
    let mut witness = RouteWitness::default();
    while current != start {
        let previous = parent[current as usize];
        debug_assert_ne!(previous, u8::MAX);
        if current == previous + 9 {
            add_ud_witness_edge(&mut witness, previous);
        } else if current + 9 == previous {
            add_ud_witness_edge(&mut witness, current);
        } else if current == previous + 1 {
            add_lr_witness_edge(&mut witness, previous);
        } else {
            debug_assert_eq!(current + 1, previous);
            add_lr_witness_edge(&mut witness, current);
        }
        current = previous;
    }
    witness
}

fn reconstruct_shortest_path(
    parent: &[u8; CELL_COUNT],
    start: u8,
    mut current: u8,
    distance: i16,
) -> ShortestPath {
    let mut reversed_cells = [0u8; CELL_COUNT];
    let mut len = 0usize;
    loop {
        reversed_cells[len] = current;
        len += 1;
        if current == start {
            break;
        }
        current = parent[current as usize];
        debug_assert_ne!(current, u8::MAX);
    }
    debug_assert_eq!(len as i16 - 1, distance);

    let mut path = ShortestPath {
        distance,
        cells: 0,
        h_rank: [-1; 64],
        v_rank: [-1; 64],
    };
    let mut edge_rank = 0i16;
    for index in (0..len).rev() {
        let from = reversed_cells[index];
        path.cells |= 1u128 << from;
        if index > 0 {
            let to = reversed_cells[index - 1];
            add_shortest_path_edge(&mut path, from, to, edge_rank);
            edge_rank += 1;
        }
    }
    path
}

#[inline]
fn add_shortest_path_edge(path: &mut ShortestPath, from: u8, to: u8, rank: i16) {
    match to as i16 - from as i16 {
        9 => add_ud_path_rank(path, from, rank),
        -9 => add_ud_path_rank(path, to, rank),
        1 => add_lr_path_rank(path, from, rank),
        -1 => add_lr_path_rank(path, to, rank),
        difference => debug_assert!(false, "non-adjacent parent edge: {difference}"),
    }
}

#[inline]
fn add_ud_path_rank(path: &mut ShortestPath, edge: u8, rank: i16) {
    let col = edge % 9;
    let row = edge / 9;
    if col < 8 {
        set_path_rank(&mut path.h_rank[(row * 8 + col) as usize], rank);
    }
    if col > 0 {
        set_path_rank(&mut path.h_rank[(row * 8 + col - 1) as usize], rank);
    }
}

#[inline]
fn add_lr_path_rank(path: &mut ShortestPath, left_cell: u8, rank: i16) {
    let col = left_cell % 9;
    let row = left_cell / 9;
    if row < 8 {
        set_path_rank(&mut path.v_rank[(row * 8 + col) as usize], rank);
    }
    if row > 0 {
        set_path_rank(&mut path.v_rank[((row - 1) * 8 + col) as usize], rank);
    }
}

#[inline]
fn set_path_rank(existing: &mut i16, rank: i16) {
    if *existing < 0 {
        *existing = rank;
    }
}

#[inline]
fn add_ud_witness_edge(witness: &mut RouteWitness, edge: u8) {
    witness.ud = witness.ud.union(CellBits::one(edge));
    witness.h_touch |= ud_edge_wall_touches(edge);
}

#[inline]
fn ud_edge_wall_touches(edge: u8) -> u64 {
    let col = edge % 9;
    let row = edge / 9;
    let mut touches = 0u64;
    if col < 8 {
        touches |= 1u64 << (row * 8 + col);
    }
    if col > 0 {
        touches |= 1u64 << (row * 8 + col - 1);
    }
    touches
}

#[inline]
fn add_lr_witness_edge(witness: &mut RouteWitness, left_cell: u8) {
    witness.lr = witness.lr.union(CellBits::one(left_cell));
    witness.v_touch |= lr_edge_wall_touches(left_cell);
}

#[inline]
fn lr_edge_wall_touches(left_cell: u8) -> u64 {
    let col = left_cell % 9;
    let row = left_cell / 9;
    let mut touches = 0u64;
    if row < 8 {
        touches |= 1u64 << (row * 8 + col);
    }
    if row > 0 {
        touches |= 1u64 << ((row - 1) * 8 + col);
    }
    touches
}

#[cfg(test)]
mod tests {
    use super::{
        distance_to_row, distance_to_row_for_wall, distances_to_row, pawn_goal_distances,
        route_set_to_row, shortest_path_to_row, DistanceQuery, Topology,
    };
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::{start_state, winner, Action, ActionKind, CELL_COUNT};

    #[inline]
    fn random_u64(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *seed
    }

    fn random_wall(legal: &MoveList, seed: &mut u64) -> Option<Action> {
        let mut count = 0usize;
        for index in 0..legal.len() {
            if legal.get(index).kind != ActionKind::Pawn {
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let mut selected = random_u64(seed) as usize % count;
        for index in 0..legal.len() {
            let action = legal.get(index);
            if action.kind != ActionKind::Pawn {
                if selected == 0 {
                    return Some(action);
                }
                selected -= 1;
            }
        }
        unreachable!()
    }

    /// The pre-speedup queue BFS, using the old independent edge layouts.
    /// Keeping this test-only oracle separate from `Topology` and `step`
    /// prevents a bit-coordinate bug from agreeing with itself.
    fn reference_distances_to_row(h: u64, v: u64, goal_row: u8) -> [i16; CELL_COUNT] {
        let mut blocked_ud = 0u128;
        let mut horizontal = h;
        while horizontal != 0 {
            let slot = horizontal.trailing_zeros() as u8;
            horizontal &= horizontal - 1;
            let edge = (slot / 8) * 9 + slot % 8;
            blocked_ud |= (1u128 << edge) | (1u128 << (edge + 1));
        }

        let mut blocked_lr = 0u128;
        let mut vertical = v;
        while vertical != 0 {
            let slot = vertical.trailing_zeros() as u8;
            vertical &= vertical - 1;
            let edge = (slot / 8) * 8 + slot % 8;
            blocked_lr |= (1u128 << edge) | (1u128 << (edge + 8));
        }

        let mut distances = [-1i16; CELL_COUNT];
        let mut queue = [0u8; CELL_COUNT];
        let mut tail = 0usize;
        for col in 0..9u8 {
            let cell = goal_row * 9 + col;
            distances[cell as usize] = 0;
            queue[tail] = cell;
            tail += 1;
        }

        let mut head = 0usize;
        while head < tail {
            let current = queue[head];
            head += 1;
            let next_distance = distances[current as usize] + 1;
            let col = current % 9;
            let row = current / 9;

            if row < 8 && blocked_ud & (1u128 << current) == 0 {
                reference_add(current + 9, next_distance, &mut distances, &mut queue, &mut tail);
            }
            if row > 0 && blocked_ud & (1u128 << (current - 9)) == 0 {
                reference_add(current - 9, next_distance, &mut distances, &mut queue, &mut tail);
            }
            if col < 8 && blocked_lr & (1u128 << (row * 8 + col)) == 0 {
                reference_add(current + 1, next_distance, &mut distances, &mut queue, &mut tail);
            }
            if col > 0 && blocked_lr & (1u128 << (row * 8 + col - 1)) == 0 {
                reference_add(current - 1, next_distance, &mut distances, &mut queue, &mut tail);
            }
        }
        distances
    }

    #[inline]
    fn reference_add(
        cell: u8,
        distance: i16,
        distances: &mut [i16; CELL_COUNT],
        queue: &mut [u8; CELL_COUNT],
        tail: &mut usize,
    ) {
        if distances[cell as usize] < 0 {
            distances[cell as usize] = distance;
            queue[*tail] = cell;
            *tail += 1;
        }
    }

    #[test]
    fn empty_board_distances() {
        let state = start_state();
        let topology = Topology::from_walls(0, 0);
        assert_eq!(distance_to_row(&topology, state.p0, 8), 8);
        assert_eq!(distance_to_row(&topology, state.p1, 0), 8);
    }

    #[test]
    fn paired_pawn_goal_distances_preserve_independent_edge_cases() {
        let cases = [
            ("both straight", Topology::default(), 4, 8 * 9 + 4),
            ("both already home", Topology::default(), 8 * 9 + 3, 5),
            ("both unreachable", Topology::from_walls(u64::MAX, 0), 4, 8 * 9 + 4),
            ("one home one unreachable", Topology::from_walls(u64::MAX, 0), 8 * 9 + 3, 8 * 9 + 5),
            ("one detour", Topology::from_walls(1 << 3, 0), 4, 8 * 9 + 6),
            (
                "asymmetric detours",
                Topology::from_walls(0x0080_0402_0010_0008, 0x0004_2000_0100_0040),
                2 * 9 + 1,
                7 * 9 + 7,
            ),
        ];

        for (label, topology, p0, p1) in cases {
            assert_eq!(
                pawn_goal_distances(&topology, p0, p1),
                (
                    distance_to_row(&topology, p0, 8),
                    distance_to_row(&topology, p1, 0),
                ),
                "{label}",
            );
        }
    }

    #[test]
    fn bitboard_bfs_matches_naive_on_500_random_positions() {
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut state = start_state();
        let mut dense_samples = 0usize;

        for sample in 0..500 {
            let topology = Topology::from_walls(state.h, state.v);
            let reference_p0 = reference_distances_to_row(state.h, state.v, 8);
            let reference_p1 = reference_distances_to_row(state.h, state.v, 0);
            let actual_p0 = distances_to_row(&topology, 8);
            let actual_p1 = distances_to_row(&topology, 0);

            for cell in 0..CELL_COUNT as u8 {
                assert_eq!(
                    actual_p0.get(cell),
                    reference_p0[cell as usize],
                    "sample={sample} goal=8 cell={cell} state={}",
                    state.to_canonical_string(),
                );
                assert_eq!(
                    actual_p1.get(cell),
                    reference_p1[cell as usize],
                    "sample={sample} goal=0 cell={cell} state={}",
                    state.to_canonical_string(),
                );
            }
            assert_eq!(
                distance_to_row(&topology, state.p0, 8),
                reference_p0[state.p0 as usize],
                "sample={sample} p0 state={}",
                state.to_canonical_string(),
            );
            assert_eq!(
                distance_to_row(&topology, state.p1, 0),
                reference_p1[state.p1 as usize],
                "sample={sample} p1 state={}",
                state.to_canonical_string(),
            );
            assert_eq!(
                pawn_goal_distances(&topology, state.p0, state.p1),
                (
                    reference_p0[state.p0 as usize],
                    reference_p1[state.p1 as usize],
                ),
                "sample={sample} paired state={}",
                state.to_canonical_string(),
            );

            if state.h.count_ones() + state.v.count_ones() >= 12 {
                dense_samples += 1;
            }
            if winner(&state) >= 0 {
                state = start_state();
                continue;
            }

            let mut legal = MoveList::new();
            legal_actions(&state, &mut legal);
            if legal.len() == 0 {
                state = start_state();
                continue;
            }
            // Fill legal walls first so every playout reaches wall-dense
            // positions, then randomize pawn play until the game ends.
            let action = random_wall(&legal, &mut seed).unwrap_or_else(|| {
                let index = random_u64(&mut seed) as usize % legal.len();
                legal.get(index)
            });
            state = state.apply(action);
        }

        assert!(
            dense_samples >= 100,
            "only generated {dense_samples} wall-dense samples"
        );
    }

    #[test]
    fn incremental_adjacency_matches_recomputed_random_wall_sequences() {
        let mut seed = 0x1319_8a2e_0370_7344u64;
        let mut updates = 0usize;

        for sequence in 0..32 {
            let mut state = start_state();
            let mut incremental = Topology::default();
            for step in 0..20 {
                let mut legal = MoveList::new();
                legal_actions(&state, &mut legal);
                let Some(action) = random_wall(&legal, &mut seed) else {
                    break;
                };
                incremental = match action.kind {
                    ActionKind::Horizontal => incremental.with_horizontal(action.pos),
                    ActionKind::Vertical => incremental.with_vertical(action.pos),
                    ActionKind::Pawn => unreachable!(),
                };
                state = state.apply(action);
                updates += 1;
                assert_eq!(
                    incremental,
                    Topology::from_walls(state.h, state.v),
                    "sequence={sequence} step={step} state={}",
                    state.to_canonical_string(),
                );
            }
        }

        assert!(updates >= 500, "only exercised {updates} wall updates");
    }

    #[test]
    fn tight_masks_exclude_edges_already_blocked() {
        let topology = Topology::from_walls(1, 0);
        let distances = distances_to_row(&topology, 8);
        assert!(!distances.horizontal_wall_touches_tight_edge(0));
    }

    #[test]
    fn unique_shortest_edges_follow_the_empty_board_file() {
        let topology = Topology::default();
        let distances = distances_to_row(&topology, 8);
        let edges = distances
            .unique_pawn_shortest_edges(&topology, 4)
            .expect("the empty-board e-file route is unique");
        let expected = (0..8).fold(0u64, |mask, row| {
            mask | (1u64 << (row * 8 + 3)) | (1u64 << (row * 8 + 4))
        });

        assert_eq!(edges.horizontal_wall_touch_mask(), expected);
        assert_eq!(edges.vertical_wall_touch_mask(), 0);
    }

    #[test]
    fn unique_shortest_edges_reject_branches_and_missing_routes() {
        // The syntax-valid topology primitive deliberately accepts overlapping
        // walls. d1h plus e1h block the three central north edges, making e1
        // detour symmetrically through d1 or f1.
        let branched = Topology::from_walls((1u64 << 3) | (1u64 << 4), 0);
        let branched_distances = distances_to_row(&branched, 8);
        assert!(branched_distances
            .unique_pawn_shortest_edges(&branched, 4)
            .is_none());

        let blocked = Topology::from_walls(u64::MAX, 0);
        let blocked_distances = distances_to_row(&blocked, 8);
        assert_eq!(blocked_distances.get(4), -1);
        assert!(blocked_distances
            .unique_pawn_shortest_edges(&blocked, 4)
            .is_none());
    }

    #[test]
    fn unique_shortest_edges_accept_the_empty_goal_route() {
        let topology = Topology::default();
        let distances = distances_to_row(&topology, 8);
        let edges = distances
            .unique_pawn_shortest_edges(&topology, 8 * 9 + 4)
            .expect("a pawn on its goal has one empty shortest route");

        assert_eq!(edges.horizontal_wall_touch_mask(), 0);
        assert_eq!(edges.vertical_wall_touch_mask(), 0);
    }

    #[test]
    fn shortest_path_reports_cells_and_earliest_wall_touches() {
        let path = shortest_path_to_row(&Topology::from_walls(0, 0), 4, 8).unwrap();
        let expected_cells = (0..=8).fold(0u128, |cells, row| cells | (1u128 << (row * 9 + 4)));

        assert_eq!(path.distance, 8);
        assert_eq!(path.cells, expected_cells);
        assert_eq!(path.h_rank[3], 0);
        assert_eq!(path.h_rank[4], 0);
        assert_eq!(path.h_rank[11], 1);
        assert_eq!(path.h_rank[12], 1);
        assert_eq!(path.h_rank[59], 7);
        assert_eq!(path.h_rank[60], 7);
        assert_eq!(path.h_rank[0], -1);
        assert!(path.v_rank.iter().all(|&rank| rank == -1));
    }

    #[test]
    fn route_set_proves_untouched_walls_safe() {
        let topology = Topology::from_walls(0, 0);
        let routes = route_set_to_row(&topology, 4, 8).unwrap();
        for slot in 0..64 {
            if !routes.all_touched_by_horizontal(slot) {
                assert!(distance_to_row(&topology.with_horizontal(slot), 4, 8) >= 0);
            }
            if !routes.all_touched_by_vertical(slot) {
                assert!(distance_to_row(&topology.with_vertical(slot), 4, 8) >= 0);
            }
        }
    }

    #[test]
    fn sibling_wall_distance_context_matches_topology_rebuilds() {
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        for sample in 0..1_000 {
            let horizontal = random_u64(&mut seed)
                & random_u64(&mut seed)
                & random_u64(&mut seed);
            let vertical = random_u64(&mut seed)
                & random_u64(&mut seed)
                & random_u64(&mut seed);
            let topology = Topology::from_walls(horizontal, vertical);
            let context = topology.wall_distance_context();
            let slot = (random_u64(&mut seed) & 63) as u8;
            let p0 = (random_u64(&mut seed) % 81) as u8;
            let p1 = (random_u64(&mut seed) % 81) as u8;
            let p0_query = DistanceQuery::to_row_8(p0);
            let p1_query = DistanceQuery::to_row_0(p1);

            assert_eq!(
                distance_to_row_for_wall(&context.with_horizontal(slot), &p0_query),
                distance_to_row(&topology.with_horizontal(slot), p0, 8),
                "horizontal p0 sample={sample} slot={slot}",
            );
            assert_eq!(
                distance_to_row_for_wall(&context.with_horizontal(slot), &p1_query),
                distance_to_row(&topology.with_horizontal(slot), p1, 0),
                "horizontal p1 sample={sample} slot={slot}",
            );
            assert_eq!(
                distance_to_row_for_wall(&context.with_vertical(slot), &p0_query),
                distance_to_row(&topology.with_vertical(slot), p0, 8),
                "vertical p0 sample={sample} slot={slot}",
            );
            assert_eq!(
                distance_to_row_for_wall(&context.with_vertical(slot), &p1_query),
                distance_to_row(&topology.with_vertical(slot), p1, 0),
                "vertical p1 sample={sample} slot={slot}",
            );
        }
    }

    #[test]
    fn witnesses_never_accept_a_bad_wall_in_sparse_random_topologies() {
        // This checks the witness gate against all 128 candidate wall pairs in
        // varied (including parser-invalid) topologies.  A candidate omitted by
        // the gate must leave at least one retained path intact.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..128 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let a = seed;
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let b = seed;
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let c = seed;
            let horizontal = a & b & c;
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let d = seed;
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let e = seed;
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = seed;
            let vertical = d & e & f;
            let topology = Topology::from_walls(horizontal, vertical);
            let start = (seed % 81) as u8;
            let goal = if seed & 1 == 0 { 0 } else { 8 };
            if let Some(routes) = route_set_to_row(&topology, start, goal) {
                for slot in 0..64 {
                    if !routes.all_touched_by_horizontal(slot) {
                        assert!(distance_to_row(&topology.with_horizontal(slot), start, goal) >= 0);
                    }
                    if !routes.all_touched_by_vertical(slot) {
                        assert!(distance_to_row(&topology.with_vertical(slot), start, goal) >= 0);
                    }
                }
            }
        }
    }
}
