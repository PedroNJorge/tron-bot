"""Samples from tournament transcripts, to fine-tune on chosen teams.

    python tools/gen_from_transcripts.py path/to/transcripts --teams teamA teamB
"""

import argparse
import ctypes as ct
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from gen_theta0 import Recorder  # noqa: E402
from learning.features import MOVES, alive, final_values, lib, set_move, to_state, view  # noqa: E402

HEADINGS = {"N": "north", "E": "east", "S": "south", "W": "west"}


def parse(path):
    lines = path.read_text().split("\n")
    first = next((i for i, line in enumerate(lines) if line.startswith("START:")), None)
    if first is None:
        return None  # older transcripts have no moves
    names, starts, i = [], [], first + 1
    while lines[i].strip():
        m = re.match(r"\s+(\S+)\s+(\d+),(\d+) ([NESW])", lines[i])
        names.append(m[1])
        starts.append((int(m[3]), int(m[2]), HEADINGS[m[4]]))  # the file gives x,y
        i += 1
    turns = {}
    for line in lines[i:]:
        m = re.match(r"\s*(\d+)\s+(\S+)\s+(forward|left|right)\s", line)
        if m:
            turns.setdefault(int(m[1]), {})[m[2]] = MOVES.index(m[3])
    return names, starts, turns


def convert(path, out, teams, keep, rng):
    parsed = parse(path)
    if parsed is None:
        return 0
    names, starts, turns = parsed
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    record, death, turn = Recorder(), np.zeros(len(names), int), 0
    for turn in sorted(turns):
        living = alive(state)
        if {names[i] for i in living} != set(turns[turn]):
            raise ValueError(f"{path}: replay disagrees with the transcript at turn {turn}")
        for i in living:
            if names[i] in teams and rng.random() < keep:
                record.add(view(state, i), turns[turn][names[i]], i)
        for i in living:
            set_move(state, i, turns[turn][names[i]])
        lib.state_advance(ct.byref(state))
        for i in living:
            if not state.playern >> i & 1:
                death[i] = turn
    death[alive(state)] = turn + 1
    if not record.moves:
        return 0
    return record.save(out / f"{path.parent.name}_{path.stem}.npz", final_values(death))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--teams", nargs="+", required=True)
    parser.add_argument("--keep", type=float, default=1.0)
    parser.add_argument("--output", default=str(ROOT / "datasets" / "theta0" / "transcripts"))
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng, total = np.random.default_rng(0), 0
    for path in sorted(Path(args.folder).rglob("*.txt")):
        total += convert(path, out, set(args.teams), args.keep, rng)
    print(total, "samples written to", out)


if __name__ == "__main__":
    main()
