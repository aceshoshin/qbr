//! Compact game state plus the canonical text/action representations.

use std::fmt::Write as _;

pub const BOARD_SIDE: u8 = 9;
pub const CELL_COUNT: usize = 81;
#[cfg(test)]
pub const SLOT_COUNT: usize = 64;

/// A cell is `9 * row + col`; a wall slot is `8 * row + col`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct State {
    pub p0: u8,
    pub p1: u8,
    pub w0: u8,
    pub w1: u8,
    pub h: u64,
    pub v: u64,
    pub turn: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ActionKind {
    Pawn,
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Action {
    pub kind: ActionKind,
    /// Cell index for pawn moves; slot index for wall moves.
    pub pos: u8,
}

impl Action {
    pub const EMPTY: Self = Self {
        kind: ActionKind::Pawn,
        pos: 0,
    };
}

pub const fn start_state() -> State {
    State {
        p0: 4,
        p1: 76,
        w0: 10,
        w1: 10,
        h: 0,
        v: 0,
        turn: 0,
    }
}

#[inline]
pub const fn cell_col(cell: u8) -> u8 {
    cell % BOARD_SIDE
}

#[inline]
pub const fn cell_row(cell: u8) -> u8 {
    cell / BOARD_SIDE
}

#[inline]
pub const fn slot_col(slot: u8) -> u8 {
    slot % 8
}

#[inline]
pub const fn slot_row(slot: u8) -> u8 {
    slot / 8
}

#[inline]
pub const fn winner(state: &State) -> i8 {
    if cell_row(state.p0) == 8 {
        0
    } else if cell_row(state.p1) == 0 {
        1
    } else {
        -1
    }
}

#[inline]
pub const fn walls_left(state: &State) -> u8 {
    if state.turn == 0 {
        state.w0
    } else {
        state.w1
    }
}

pub fn action_name(action: Action) -> String {
    let mut out = String::with_capacity(3);
    match action.kind {
        ActionKind::Pawn => push_cell_name(&mut out, action.pos),
        ActionKind::Horizontal => {
            push_slot_name(&mut out, action.pos);
            out.push('h');
        }
        ActionKind::Vertical => {
            push_slot_name(&mut out, action.pos);
            out.push('v');
        }
    }
    out
}

fn push_cell_name(out: &mut String, cell: u8) {
    out.push((b'a' + cell_col(cell)) as char);
    out.push((b'1' + cell_row(cell)) as char);
}

fn push_slot_name(out: &mut String, slot: u8) {
    out.push((b'a' + slot_col(slot)) as char);
    out.push((b'1' + slot_row(slot)) as char);
}

fn parse_cell(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() != 2 || !(b'a'..=b'i').contains(&bytes[0]) || !(b'1'..=b'9').contains(&bytes[1]) {
        return None;
    }
    Some((bytes[1] - b'1') * 9 + (bytes[0] - b'a'))
}

fn parse_slot(text: &str) -> Option<u8> {
    let cell = parse_cell(text)?;
    let col = cell_col(cell);
    let row = cell_row(cell);
    if col >= 8 || row >= 8 {
        return None;
    }
    Some(row * 8 + col)
}

pub fn parse_action(text: &str) -> Option<Action> {
    let bytes = text.as_bytes();
    match bytes.len() {
        2 => Some(Action {
            kind: ActionKind::Pawn,
            pos: parse_cell(text)?,
        }),
        3 => {
            let kind = match bytes[2] {
                b'h' => ActionKind::Horizontal,
                b'v' => ActionKind::Vertical,
                _ => return None,
            };
            Some(Action {
                kind,
                pos: parse_slot(&text[..2])?,
            })
        }
        _ => None,
    }
}

/// Parses the useful ASCII subset of Python's `int()` grammar: surrounding
/// whitespace, an optional sign, leading zeroes, and single underscores
/// between digits.  These are the non-Rust spellings accepted by the oracle.
fn parse_oracle_count(text: &str) -> Option<i32> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let bytes = text.as_bytes();
    let mut index = 0usize;
    let mut negative = false;
    match bytes[0] {
        b'+' => index = 1,
        b'-' => {
            index = 1;
            negative = true;
        }
        _ => {}
    }
    if index == bytes.len() {
        return None;
    }

    let mut value = 0i32;
    let mut previous_was_digit = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_digit() {
            value = value.checked_mul(10)?.checked_add((byte - b'0') as i32)?;
            previous_was_digit = true;
        } else if byte == b'_' {
            if !previous_was_digit
                || index + 1 == bytes.len()
                || !bytes[index + 1].is_ascii_digit()
            {
                return None;
            }
            previous_was_digit = false;
        } else {
            return None;
        }
        index += 1;
    }
    Some(if negative { -value } else { value })
}

fn parse_wall_list(text: &str) -> Option<u64> {
    if text == "-" {
        return Some(0);
    }
    let mut walls = 0u64;
    for item in text.split(',') {
        let slot = parse_slot(item)?;
        let bit = 1u64 << slot;
        if walls & bit != 0 {
            return None;
        }
        walls |= bit;
    }
    Some(walls)
}

/// Syntax-only state parsing, deliberately matching the oracle: it does not
/// reject impossible wall geometry, inventory mismatches, or blocked routes.
pub fn parse_state(text: &str) -> Option<State> {
    let text = text.trim();
    let mut present = 0u8;
    let mut p0 = None;
    let mut p1 = None;
    let mut w0 = None;
    let mut w1 = None;
    let mut h = None;
    let mut v = None;
    let mut turn = None;

    for part in text.split(';') {
        let (key, value) = part.split_once('=')?;
        let bit = match key {
            "p0" => 1,
            "p1" => 2,
            "w0" => 4,
            "w1" => 8,
            "h" => 16,
            "v" => 32,
            "t" => 64,
            _ => return None,
        };
        if present & bit != 0 {
            return None;
        }
        present |= bit;
        match key {
            "p0" => p0 = Some(parse_cell(value)?),
            "p1" => p1 = Some(parse_cell(value)?),
            "w0" => {
                let n = parse_oracle_count(value)?;
                if !(0..=10).contains(&n) {
                    return None;
                }
                w0 = Some(n as u8);
            }
            "w1" => {
                let n = parse_oracle_count(value)?;
                if !(0..=10).contains(&n) {
                    return None;
                }
                w1 = Some(n as u8);
            }
            "h" => h = Some(parse_wall_list(value)?),
            "v" => v = Some(parse_wall_list(value)?),
            "t" => {
                turn = match value {
                    "0" => Some(0),
                    "1" => Some(1),
                    _ => return None,
                }
            }
            _ => unreachable!(),
        }
    }

    if present != 127 {
        return None;
    }
    let state = State {
        p0: p0?,
        p1: p1?,
        w0: w0?,
        w1: w1?,
        h: h?,
        v: v?,
        turn: turn?,
    };
    if state.p0 == state.p1 {
        return None;
    }
    Some(state)
}

impl State {
    pub fn to_canonical_string(&self) -> String {
        let mut out = String::with_capacity(80);
        out.push_str("p0=");
        push_cell_name(&mut out, self.p0);
        out.push_str(";p1=");
        push_cell_name(&mut out, self.p1);
        let _ = write!(out, ";w0={};w1={};h=", self.w0, self.w1);
        push_wall_list(&mut out, self.h);
        out.push_str(";v=");
        push_wall_list(&mut out, self.v);
        let _ = write!(out, ";t={}", self.turn);
        out
    }

    #[inline]
    pub fn apply(self, action: Action) -> State {
        let mut next = self;
        match action.kind {
            ActionKind::Pawn => {
                if next.turn == 0 {
                    next.p0 = action.pos;
                } else {
                    next.p1 = action.pos;
                }
            }
            ActionKind::Horizontal => {
                next.h |= 1u64 << action.pos;
                if next.turn == 0 {
                    next.w0 -= 1;
                } else {
                    next.w1 -= 1;
                }
            }
            ActionKind::Vertical => {
                next.v |= 1u64 << action.pos;
                if next.turn == 0 {
                    next.w0 -= 1;
                } else {
                    next.w1 -= 1;
                }
            }
        }
        next.turn ^= 1;
        next
    }
}

fn push_wall_list(out: &mut String, mut walls: u64) {
    if walls == 0 {
        out.push('-');
        return;
    }
    let mut first = true;
    while walls != 0 {
        let slot = walls.trailing_zeros() as u8;
        walls &= walls - 1;
        if !first {
            out.push(',');
        }
        first = false;
        push_slot_name(out, slot);
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_action, parse_state, start_state, ActionKind};

    #[test]
    fn parse_round_trip_and_normalizes() {
        let text = "v=h8,a1;p1=e9;w1=1_0;t=0;h=h8,a1;p0=e1;w0=+01 ";
        let state = parse_state(text).expect("oracle-valid syntax");
        assert_eq!(
            state.to_canonical_string(),
            "p0=e1;p1=e9;w0=1;w1=10;h=a1,h8;v=a1,h8;t=0"
        );
        assert_eq!(parse_state(&state.to_canonical_string()), Some(state));
        assert!(parse_state("p0=e1;p1=e9;w0=1x;w1=10;h=-;v=-;t=0").is_none());
        assert!(parse_state("p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0;").is_none());
        assert_eq!(parse_state(&start_state().to_canonical_string()), Some(start_state()));
    }

    #[test]
    fn action_parsing_is_exact() {
        assert_eq!(parse_action("e2").unwrap().kind, ActionKind::Pawn);
        assert_eq!(parse_action("h8h").unwrap().kind, ActionKind::Horizontal);
        assert!(parse_action("i8h").is_none());
        assert!(parse_action("a9v").is_none());
        assert!(parse_action("e10").is_none());
    }
}
