# QBR

QBR is a Quoridor engine: an alpha-beta search written in Rust, guided by a small
quantized NNUE evaluation network. This repository contains the engine source, the
current network (`nets/gen_r12.qnn`, 150 KB) and a small script for playing against it
in the terminal.

## Play on Windows (no build needed)

1. Download `qbr-windows-x64.zip` from the [Releases](../../releases) page and unzip it.
2. Install [Python 3.8 or newer](https://www.python.org/downloads/) if you don't have it.
3. Open a terminal in the unzipped folder and run:

```
python play.py
```

You play player 0 (starting on e1) by default. `python play.py --side 1` lets QBR move
first, and `--ms 5000` gives it 5 seconds per move (default 2 seconds).

## Build from source (Windows, Linux, macOS)

Install Rust from [rustup.rs](https://rustup.rs), then:

```
cd rust
cargo build --release
```

The engine appears at `rust/target/release/qbr` (`qbr.exe` on Windows); the build takes
under a minute. Then run `python play.py` from the repository root.

Notes:

- `rust/.cargo/config.toml` builds with `target-cpu=native` on x86-64 Linux and on the
  `windows-gnu` toolchain, so those binaries are tuned for (and may only run on) the
  machine that built them. To build a binary for other machines, set
  `RUSTFLAGS="-C target-cpu=x86-64"`.
- On the `windows-gnullvm` toolchain the default build needs `libunwind.dll` at run time.
  Build with `RUSTFLAGS="-C target-feature=+crt-static"` for a self-contained `qbr.exe`
  (that is how the release binary is built).

Check that move generation is correct (counts from the start position):

```
qbr perft "p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0" 3
```

prints 131 nodes at depth 1, 16,677 at depth 2 and 2,062,264 at depth 3.

## Board, positions and moves

- Files `a`–`i` run left to right, ranks `1`–`9` bottom to top. Player 0 starts on e1 and
  wins by reaching rank 9; player 1 starts on e9 and wins by reaching rank 1. Each player
  has 10 walls.
- A pawn move is written as the target square (`e2`), including jumps.
- A wall is its anchor square plus `h` or `v`. `e3h` lies between ranks 3 and 4 and covers
  files e and f; `e3v` lies between files e and f and covers ranks 3 and 4.
- A position is one string:
  `p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0` — the two pawns, walls left for each player, the
  horizontal and vertical walls on the board (comma-separated anchors, or `-`), and the
  side to move (`0` or `1`).

`qbr applyseq "e2 e8 e3h"` replays moves from the start and prints the resulting position
as JSON (it rejects illegal moves), which is handy for building positions.

## Engine protocol

Start the engine with the network (its `.manifest.json` must sit next to the `.qnn` file):

```
qbr qbp --feature nnue3=nets/gen_r12.qnn
```

It reads one command per line on standard input and answers on standard output.
Diagnostics go to standard error.

| Command | Reply |
|---|---|
| `id` | `id qbr` |
| `newgame` | `ready newgame` (clears the search tables) |
| `genmove <ms> <position>` | `move <move>`, or `nomove` |
| `gendepth <depth> <position>` | `move <move>` after a fixed-depth search |
| `exactmoves <position>` | exact move values as JSON for race positions with zero or one wall left, otherwise `{"available":false}` |
| `quit` | exits |

Options: `--feature threads=N` sets the search threads (default 4), `--tt-mb N` the hash
table size in MB.

Example session:

```
> id
id qbr
> genmove 1000 p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0
move e2
```

## The network

`gen_r12` is an NNUE with 547 sparse board inputs plus 8 scalar inputs, layers of 256 and
32 units, int8 weights and int32 biases. It was trained by self-play reinforcement learning.
`nets/gen_r12.qnn.manifest.json` describes the format; the engine checks the network's
SHA-256 and layout against it when loading.

## Licence

MIT — see [LICENSE](LICENSE).

Built by Alex "aceshoshin" Palmer, with Claude (Anthropic) and Codex (OpenAI) as AI coding
partners.
