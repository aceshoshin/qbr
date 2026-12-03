//! Frozen eight-position semantic benchmark shared by native and WebAssembly
//! entry layers.

use crate::movegen::{legal_actions, MoveList};
use crate::state::{parse_action, parse_state, start_state, State};

/// The exact eight positions used by `qbr bench`.
pub fn bench_positions() -> Result<Vec<State>, String> {
    let goldens = [
        "e2 e8 e3 e7 e4 e6",
        "e2 e8 e6h e3h d3v e8v",
        "e2 e8 e3 d6h c4h e7 f6v d7 e4h c7",
        "e2 e8 e3 e7 e4 e6 e5",
    ];
    let mut positions = vec![start_state()];
    for moves in goldens {
        positions.push(apply_sequence(moves)?);
    }
    let fixed = [
        "p0=e4;p1=e6;w0=8;w1=8;h=d3,d6;v=g4;t=0",
        "p0=c5;p1=g5;w0=5;w1=5;h=b2,d2,f7,h7;v=e4,e5;t=1",
        "p0=e7;p1=e3;w0=3;w1=2;h=c3,e5,g3;v=b6,d4,f6;t=0",
    ];
    for text in fixed {
        positions.push(parse_state(text).ok_or_else(|| format!("bad bench state: {text}"))?);
    }
    Ok(positions)
}

/// Replay a whitespace-separated legal move sequence from the start position.
fn apply_sequence(moves: &str) -> Result<State, String> {
    let mut state = start_state();
    for token in moves.split_whitespace() {
        let action = parse_action(token).ok_or_else(|| format!("unparseable action: {token}"))?;
        let mut legal = MoveList::new();
        legal_actions(&state, &mut legal);
        if !legal.contains(action) {
            return Err(format!("illegal action: {token}"));
        }
        state = state.apply(action);
    }
    Ok(state)
}
