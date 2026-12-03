//! Exact fixed-topology pawn-race adjudication.
//!
//! Once both wall stocks are exhausted, a topology has only 13,122 possible
//! `(p0, p1, side-to-move)` states.  The retrograde attractor below resolves
//! every state to a forced P0 win, forced P1 win, or draw while using the full
//! jump/diagonal/blocking pawn rules.  Tables are cached by wall topology so
//! the one-wall search layer can cheaply adjudicate its no-placement line and
//! every legal placement of the final wall.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

use crate::bfs::{step, Topology};
use crate::clock::Instant;
use crate::state::{cell_row, State, CELL_COUNT};

const RACE_STATE_COUNT: usize = 2 * CELL_COUNT * CELL_COUNT;
const UNKNOWN: i8 = -2;
const DRAW: i8 = -1;
const NO_CELL: u8 = u8::MAX;
const CARDINAL_DIRECTIONS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const DIAGONAL_DIRECTIONS: [[usize; 2]; 4] = [[2, 3], [3, 2], [0, 1], [1, 0]];
type CardinalNeighbors = [[u8; 4]; CELL_COUNT];
// One one-wall query can touch 97 topologies (base plus the deliberately
// capped 96 placements). Retain two complete families across nearby moves.
const TABLE_CACHE_CAPACITY: usize = 256;

/// Exact exhausted-wall reachability result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ZeroWallOutcome {
    Win { winner: u8 },
    Draw,
}

/// Whether a cache miss may construct a fixed-topology table.
///
/// Timed search owns one absolute construction deadline for the whole move;
/// helpers are cache-only so Lazy-SMP can never duplicate or wait for a build.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RaceBuildPolicy {
    Unlimited,
    Until(Instant),
    CachedOnly,
}

/// Bounded per-game topology LRU. The mutex protects only short lookup and
/// insertion operations; expensive retrograde construction happens outside it.
#[derive(Default)]
pub(crate) struct RaceTableCache {
    entries: Mutex<VecDeque<((u64, u64), Arc<[i8]>)>>,
}

static EXACT_TABLE_CACHE: OnceLock<RaceTableCache> = OnceLock::new();

#[inline]
const fn race_index(p0: u8, p1: u8, side_to_move: u8) -> usize {
    (side_to_move as usize * CELL_COUNT + p0 as usize) * CELL_COUNT + p1 as usize
}

#[inline]
const fn index_side(index: usize) -> u8 {
    (index / (CELL_COUNT * CELL_COUNT)) as u8
}

fn cardinal_neighbors(topology: &Topology) -> CardinalNeighbors {
    let mut neighbors = [[NO_CELL; 4]; CELL_COUNT];
    for cell in 0..CELL_COUNT as u8 {
        for (direction, (dc, dr)) in CARDINAL_DIRECTIONS.into_iter().enumerate() {
            neighbors[cell as usize][direction] = step(topology, cell, dc, dr).unwrap_or(NO_CELL);
        }
    }
    neighbors
}

/// Return sorted legal pawn destinations under one already-built topology.
/// This is the same canonical rule used by move generation: jump straight
/// over an adjacent pawn when possible, otherwise take either open diagonal.
fn pawn_destinations(
    neighbors: &CardinalNeighbors,
    me: u8,
    opponent: u8,
    out: &mut [u8; 5],
) -> usize {
    let mut destinations = 0u128;
    let mine = neighbors[me as usize];
    let theirs = neighbors[opponent as usize];
    for direction in 0..4 {
        let target = mine[direction];
        if target == NO_CELL {
            continue;
        }
        if target != opponent {
            destinations |= 1u128 << target;
            continue;
        }

        let behind = theirs[direction];
        if behind != NO_CELL {
            destinations |= 1u128 << behind;
            continue;
        }

        for side_direction in DIAGONAL_DIRECTIONS[direction] {
            let side = theirs[side_direction];
            if side != NO_CELL {
                destinations |= 1u128 << side;
            }
        }
    }

    let mut len = 0;
    while destinations != 0 {
        out[len] = destinations.trailing_zeros() as u8;
        destinations &= destinations - 1;
        len += 1;
    }
    len
}

#[inline]
fn construction_expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|deadline| Instant::now() >= deadline)
}

/// Build one topology table, abandoning partial work once the caller's shared
/// construction slice expires. Returning `None` is always sound: search simply
/// omits the exact shortcut at that node.
fn solve_topology_until(
    horizontal: u64,
    vertical: u64,
    deadline: Option<Instant>,
) -> Option<Arc<[i8]>> {
    if construction_expired(deadline) {
        return None;
    }
    let topology = Topology::from_walls(horizontal, vertical);
    let neighbors = cardinal_neighbors(&topology);
    let mut values = vec![UNKNOWN; RACE_STATE_COUNT];
    if construction_expired(deadline) {
        return None;
    }
    let mut remaining = vec![0u8; RACE_STATE_COUNT];
    let mut children = vec![[0u16; 5]; RACE_STATE_COUNT];
    let mut predecessor_counts = vec![0u8; RACE_STATE_COUNT];
    let mut queue = VecDeque::new();
    if construction_expired(deadline) {
        return None;
    }
    let mut generated = 0usize;
    for side_to_move in 0..=1 {
        for p0 in 0..CELL_COUNT as u8 {
            for p1 in 0..CELL_COUNT as u8 {
                generated += 1;
                if generated & 63 == 0 && construction_expired(deadline) {
                    return None;
                }
                if p0 == p1 {
                    continue;
                }
                let index = race_index(p0, p1, side_to_move);
                let terminal_winner = if cell_row(p0) == 8 {
                    Some(0)
                } else if cell_row(p1) == 0 {
                    Some(1)
                } else {
                    None
                };
                if let Some(winner) = terminal_winner {
                    values[index] = winner;
                    queue.push_back(index as u16);
                    continue;
                }

                let (me, opponent) = if side_to_move == 0 {
                    (p0, p1)
                } else {
                    (p1, p0)
                };
                let mut destinations = [0u8; 5];
                let count = pawn_destinations(&neighbors, me, opponent, &mut destinations);
                remaining[index] = count as u8;
                for (child_slot, destination) in
                    destinations.into_iter().take(count).enumerate()
                {
                    let (child_p0, child_p1) = if side_to_move == 0 {
                        (destination, p1)
                    } else {
                        (p0, destination)
                    };
                    let child = race_index(child_p0, child_p1, side_to_move ^ 1);
                    children[index][child_slot] = child as u16;
                    predecessor_counts[child] += 1;
                }
            }
        }
    }

    // Compact CSR predecessor storage avoids 13,122 tiny heap allocations per
    // topology. This matters because one exact one-wall query can build a
    // family of several final-wall tables.
    let mut predecessor_offsets = vec![0usize; RACE_STATE_COUNT + 1];
    for index in 0..RACE_STATE_COUNT {
        if index & 255 == 0 && construction_expired(deadline) {
            return None;
        }
        predecessor_offsets[index + 1] =
            predecessor_offsets[index] + predecessor_counts[index] as usize;
    }
    let mut predecessor_cursors = predecessor_offsets[..RACE_STATE_COUNT].to_vec();
    let mut predecessors = vec![0u16; predecessor_offsets[RACE_STATE_COUNT]];
    for source in 0..RACE_STATE_COUNT {
        if source & 255 == 0 && construction_expired(deadline) {
            return None;
        }
        for child_slot in 0..remaining[source] as usize {
            let child = children[source][child_slot] as usize;
            let cursor = &mut predecessor_cursors[child];
            predecessors[*cursor] = source as u16;
            *cursor += 1;
        }
    }
    drop(children);
    drop(predecessor_counts);
    drop(predecessor_cursors);

    let mut propagated = 0usize;
    while let Some(child) = queue.pop_front() {
        propagated += 1;
        if propagated & 255 == 0 && construction_expired(deadline) {
            return None;
        }
        let child = child as usize;
        let child_winner = values[child];
        debug_assert!((0..=1).contains(&child_winner));
        for &predecessor in
            &predecessors[predecessor_offsets[child]..predecessor_offsets[child + 1]]
        {
            let predecessor = predecessor as usize;
            if values[predecessor] != UNKNOWN {
                continue;
            }

            if index_side(predecessor) == child_winner as u8 {
                values[predecessor] = child_winner;
                queue.push_back(predecessor as u16);
            } else {
                remaining[predecessor] -= 1;
                if remaining[predecessor] == 0 {
                    values[predecessor] = child_winner;
                    queue.push_back(predecessor as u16);
                }
            }
        }
    }

    // Unknown states are outside either player's reachability attractor and
    // therefore draws, matching the referee adjudicator.
    for (index, value) in values.iter_mut().enumerate() {
        if index & 255 == 0 && construction_expired(deadline) {
            return None;
        }
        if *value == UNKNOWN {
            *value = DRAW;
        }
    }
    if construction_expired(deadline) {
        return None;
    }
    let table = Arc::from(values);
    (!construction_expired(deadline)).then_some(table)
}

impl RaceTableCache {
    fn table_for(
        &self,
        horizontal: u64,
        vertical: u64,
        policy: RaceBuildPolicy,
    ) -> Option<Arc<[i8]>> {
        let key = (horizontal, vertical);
        if matches!(policy, RaceBuildPolicy::Unlimited) {
            // Untimed exact callers preserve the old build de-duplication:
            // only this path may wait, and it has no deadline to violate.
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(index) = entries
                .iter()
                .rposition(|(candidate, _)| *candidate == key)
            {
                let entry = entries.remove(index).expect("cached race table");
                let table = Arc::clone(&entry.1);
                entries.push_back(entry);
                return Some(table);
            }
            let table = solve_topology_until(horizontal, vertical, None)?;
            if entries.len() == TABLE_CACHE_CAPACITY {
                entries.pop_front();
            }
            entries.push_back((key, Arc::clone(&table)));
            return Some(table);
        }

        {
            // Timed lanes never wait behind even a short LRU operation. Missing
            // a contended hit only omits the shortcut at this node.
            let mut entries = match self.entries.try_lock() {
                Ok(entries) => entries,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => return None,
            };
            if let Some(index) = entries
                .iter()
                .rposition(|(candidate, _)| *candidate == key)
            {
                let entry = entries.remove(index).expect("cached race table");
                let table = Arc::clone(&entry.1);
                entries.push_back(entry);
                return Some(table);
            }
        }

        let deadline = match policy {
            RaceBuildPolicy::Until(deadline) => Some(deadline),
            RaceBuildPolicy::CachedOnly => return None,
            RaceBuildPolicy::Unlimited => unreachable!("handled above"),
        };
        let table = solve_topology_until(horizontal, vertical, deadline)?;

        let mut entries = match self.entries.try_lock() {
            Ok(entries) => entries,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            // The local table is already complete and exact. Use it for this
            // probe without caching rather than let a pre-empted helper extend
            // a timed reply while holding the short LRU guard.
            Err(TryLockError::WouldBlock) => return Some(table),
        };
        // Another unbounded caller may have completed the same table while we
        // built outside the lock. Prefer its entry and retain a single copy.
        if let Some(index) = entries
            .iter()
            .rposition(|(candidate, _)| *candidate == key)
        {
            let entry = entries.remove(index).expect("cached race table");
            let existing = Arc::clone(&entry.1);
            entries.push_back(entry);
            return Some(existing);
        }
        if entries.len() == TABLE_CACHE_CAPACITY {
            entries.pop_front();
        }
        entries.push_back((key, Arc::clone(&table)));
        Some(table)
    }

    /// Exact winner/draw using this cache and the caller's miss policy.
    pub(crate) fn exact_zero_wall_outcome(
        &self,
        state: &State,
        policy: RaceBuildPolicy,
    ) -> Option<ZeroWallOutcome> {
        if state.w0 != 0 || state.w1 != 0 || state.p0 == state.p1 {
            return None;
        }
        let table = self.table_for(state.h, state.v, policy)?;
        let value = table[race_index(state.p0, state.p1, state.turn)];
        Some(match value {
            0 | 1 => ZeroWallOutcome::Win {
                winner: value as u8,
            },
            _ => ZeroWallOutcome::Draw,
        })
    }

    pub(crate) fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

/// Exact winner/draw for an exhausted-wall position.
pub(crate) fn exact_zero_wall_outcome(state: &State) -> Option<ZeroWallOutcome> {
    EXACT_TABLE_CACHE
        .get_or_init(RaceTableCache::default)
        .exact_zero_wall_outcome(state, RaceBuildPolicy::Unlimited)
}

/// SOL-1 cost-card probe support: drop every cached fixed-topology table so
/// the next exact query pays the full cold retrograde-construction cost.
/// Measurement-only; production search never calls this.
pub(crate) fn clear_exact_table_cache() {
    if let Some(cache) = EXACT_TABLE_CACHE.get() {
        cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::{
        cardinal_neighbors, exact_zero_wall_outcome, pawn_destinations, RaceBuildPolicy,
        RaceTableCache, ZeroWallOutcome,
    };
    use crate::bfs::Topology;
    use crate::movegen::{legal_actions, MoveList};
    use crate::state::{parse_state, ActionKind, State, CELL_COUNT};

    #[test]
    fn retrograde_pawn_generator_matches_canonical_movegen() {
        let topologies = [
            (0, 0),
            (0x0000_0000_0000_0081, 0x0000_0000_0001_0100),
            (0x0101_0808_4040_0202, 0x2020_0404_1010_8080),
        ];
        for (h, v) in topologies {
            let topology = Topology::from_walls(h, v);
            let neighbors = cardinal_neighbors(&topology);
            for turn in 0..=1 {
                for p0 in 0..CELL_COUNT as u8 {
                    for p1 in 0..CELL_COUNT as u8 {
                        if p0 == p1 {
                            continue;
                        }
                        let state = State {
                            p0,
                            p1,
                            w0: 0,
                            w1: 0,
                            h,
                            v,
                            turn,
                        };
                        let mut canonical = MoveList::new();
                        legal_actions(&state, &mut canonical);
                        let mut actual = [0u8; 5];
                        let (me, opponent) = if turn == 0 { (p0, p1) } else { (p1, p0) };
                        let count = pawn_destinations(&neighbors, me, opponent, &mut actual);
                        let expected: Vec<u8> = (0..canonical.len())
                            .map(|index| canonical.get(index))
                            .filter(|action| action.kind == ActionKind::Pawn)
                            .map(|action| action.pos)
                            .collect();
                        // Terminal states deliberately have no canonical legal
                        // moves; transition generation never asks for them.
                        if crate::state::winner(&state) < 0 {
                            assert_eq!(&actual[..count], expected.as_slice());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn audit_zero_wall_children_use_pawn_interaction() {
        let false_saving_wall = parse_state(
            "p0=b8;p1=h7;w0=0;w1=0;h=d1,h1,c2,f2,b4,f5,a6,d6,h6,c7,g8,a8;v=b3,a4,e4,g5,c6,d7,h7,b8;t=0",
        )
        .unwrap();
        assert!(matches!(
            exact_zero_wall_outcome(&false_saving_wall),
            Some(ZeroWallOutcome::Win { winner: 0, .. })
        ));

        let f8h_child = parse_state(
            "p0=g8;p1=d8;w0=0;w1=0;h=g1,a2,d2,f2,h2,f4,a5,c7,h8,f8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=0",
        )
        .unwrap();
        assert!(matches!(
            exact_zero_wall_outcome(&f8h_child),
            Some(ZeroWallOutcome::Win { winner: 1, .. })
        ));

        let reachable_draw = parse_state(
            "p0=g4;p1=g3;w0=0;w1=0;h=a1,c1,e1,g2,c4,e4,c5,e5,a6,g7,c8,e8,h8;v=f1,b3,g3,f5,c6,b7,f7;t=0",
        )
        .unwrap();
        assert_eq!(
            exact_zero_wall_outcome(&reachable_draw),
            Some(ZeroWallOutcome::Draw)
        );
    }

    #[test]
    fn timed_cache_skips_cold_misses_but_keeps_hits_after_slice_expiry() {
        let state = parse_state(
            "p0=g8;p1=d8;w0=0;w1=0;h=g1,a2,d2,f2,h2,f4,a5,c7,h8;v=f1,b2,g3,h3,c4,b5,a6,e6,f6,e8;t=0",
        )
        .unwrap();
        let cache = RaceTableCache::default();

        assert_eq!(
            cache.exact_zero_wall_outcome(&state, RaceBuildPolicy::CachedOnly),
            None,
        );
        assert_eq!(
            cache.exact_zero_wall_outcome(&state, RaceBuildPolicy::Until(Instant::now())),
            None,
        );

        let expected = cache
            .exact_zero_wall_outcome(&state, RaceBuildPolicy::Unlimited)
            .unwrap();
        assert_eq!(
            cache.exact_zero_wall_outcome(&state, RaceBuildPolicy::Until(Instant::now())),
            Some(expected),
        );

        cache.clear();
        assert_eq!(
            cache.exact_zero_wall_outcome(&state, RaceBuildPolicy::CachedOnly),
            None,
        );
    }
}
