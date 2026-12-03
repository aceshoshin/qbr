#!/usr/bin/env python3
"""Play Quoridor against QBR in the terminal.

    python play.py                 # you are player 0 (start e1, aim for rank 9), 2 s per engine move
    python play.py --side 1        # you are player 1 (start e9, aim for rank 1); QBR moves first
    python play.py --ms 5000       # give QBR 5 seconds per move

Moves use the engine's notation: a pawn move is the target square (e2), a wall is
its anchor square plus h or v (e3h, c5v). Type 'undo' to take back your last move,
'quit' to stop. Needs only Python 3.8+ and a built engine (see README.md).
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = 'qbr.exe' if os.name == 'nt' else 'qbr'
FILES = 'abcdefghi'


def default_engine():
    beside = os.path.join(HERE, EXE)                 # the Windows release zip puts qbr.exe next to this script
    return beside if os.path.exists(beside) else os.path.join(HERE, 'rust', 'target', 'release', EXE)


def apply_moves(engine, moves):
    """Ask the engine to replay the moves from the start; returns its JSON reply or an error string."""
    r = subprocess.run([engine, 'applyseq', ' '.join(moves)], capture_output=True, text=True)
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip().replace('qbr: ', '')
    return json.loads(r.stdout)


def parse_state(text):
    s = dict(part.split('=', 1) for part in text.split(';'))
    walls = lambda v: [] if v == '-' else v.split(',')
    return s['p0'], s['p1'], int(s['w0']), int(s['w1']), walls(s['h']), walls(s['v']), int(s['t'])


def draw(state_text):
    p0, p1, w0, w1, hw, vw, _ = parse_state(state_text)
    W, H = 37, 19
    g = [[' '] * W for _ in range(H)]
    for line in range(0, H, 2):                     # grid lines
        for c in range(W):
            g[line][c] = '+' if c % 4 == 0 else '-'
    for line in range(1, H, 2):
        for c in range(0, W, 4):
            g[line][c] = '|'
    cell = lambda sq: (2 * (9 - int(sq[1:])) + 1, 4 * FILES.index(sq[0]) + 2)
    for sq, mark in ((p0, '0'), (p1, '1')):
        r, c = cell(sq); g[r][c] = mark
    for w in hw:                                    # e3h: between ranks 3 and 4, files e and f
        j, r = FILES.index(w[0]), int(w[1:])
        line = 2 * (9 - r)
        for c in range(4 * j + 1, 4 * j + 8):
            g[line][c] = '='
    for w in vw:                                    # e3v: between files e and f, ranks 3 and 4
        j, r = FILES.index(w[0]), int(w[1:])
        col = 4 * (j + 1)
        for line in range(2 * (9 - r) - 1, 2 * (9 - r) + 2):
            g[line][col] = '#'
    out = ['     ' + '   '.join(FILES)]
    for i, row in enumerate(g):
        label = str(9 - i // 2) if i % 2 else ' '
        out.append(f' {label} ' + ''.join(row))
    out.append(f'   walls left: player 0 = {w0}, player 1 = {w1}')
    return '\n'.join(out)


class Engine:
    def __init__(self, path, net):
        self.p = subprocess.Popen([path, 'qbp', '--feature', f'nnue3={net}'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.ask('newgame', 'ready')

    def ask(self, line, want):
        self.p.stdin.write(line + '\n'); self.p.stdin.flush()
        while True:
            reply = self.p.stdout.readline()
            if not reply:
                sys.exit('engine stopped unexpectedly')
            reply = reply.strip()
            if reply.startswith(want) or reply.startswith(('error', 'nomove')):
                return reply

    def close(self):
        try:
            self.p.stdin.write('quit\n'); self.p.stdin.flush(); self.p.wait(5)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser(description='Play Quoridor against QBR.')
    ap.add_argument('--side', type=int, choices=(0, 1), default=0, help='your side: 0 starts e1 and moves first (default), 1 starts e9')
    ap.add_argument('--ms', type=int, default=2000, help='engine thinking time per move in milliseconds (default 2000)')
    ap.add_argument('--engine', default=default_engine(), help='path to the qbr binary')
    ap.add_argument('--net', default=os.path.join(HERE, 'nets', 'gen_r12.qnn'), help='NNUE net file (.qnn, with its .manifest.json beside it)')
    a = ap.parse_args()
    if not os.path.exists(a.engine):
        sys.exit(f'engine not found at {a.engine} - build it first: cd rust && cargo build --release')
    eng = Engine(a.engine, a.net)
    moves = []
    try:
        while True:
            info = apply_moves(a.engine, moves)
            print('\n' + draw(info['state']))
            if info['dist0'] == 0 or info['dist1'] == 0:
                winner = 0 if info['dist0'] == 0 else 1
                print(f"\nPlayer {winner} wins - {'you' if winner == a.side else 'QBR'}.")
                print('Moves:', ' '.join(moves))
                break
            if info['side'] == a.side:
                mv = input(f'\nmove {len(moves) + 1}, your move (player {a.side}): ')
                mv = mv.replace('﻿', '').replace('ï»¿', '').strip()   # drop a byte-order mark from piped input
                if mv in ('quit', 'exit'):
                    break
                if mv == 'undo':
                    moves = moves[:-2] if len(moves) >= 2 else []
                    eng.ask('newgame', 'ready')
                    continue
                check = apply_moves(a.engine, moves + [mv])
                if isinstance(check, str):
                    print(' ', check)
                    continue
                moves.append(mv)
            else:
                print(f'\nQBR is thinking ({a.ms} ms)...')
                reply = eng.ask(f"genmove {a.ms} {info['state']}", 'move')
                if not reply.startswith('move '):
                    sys.exit(f'engine replied: {reply}')
                mv = reply.split()[1]
                print('QBR plays', mv)
                moves.append(mv)
    finally:
        eng.close()


if __name__ == '__main__':
    main()
