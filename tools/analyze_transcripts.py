"""Rank and survival statistics per team from the tournament transcripts.

    python tools/analyze_transcripts.py transcripts --since 2026-11-24
    python tools/analyze_transcripts.py transcripts --since 2026-11-24 --team por-definir-ia --split 2026-12-01
    python tools/analyze_transcripts.py transcripts --team por-definir-ia --by-week --csv rows.csv

The number of riders and the time limit changed over the tournament (6 riders at 1000 ms on the
first day, 16 riders at 1500 ms from 24 Nov), so by default every rank is rescaled to a
16-rider field, rank16 = 1 + 15 (rank - 1) / (riders - 1), and games with fewer than
--min-players riders are left out. Average is 8.5.  "surv_frac" is the survival divided by the
longest survival in the same game, which compares games of different lengths.
"""

import argparse
import csv
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROW = re.compile(r"^\s*(\S)/(\S)\s+(\S+)\s+(\d+(?:\.\d+)?)\s+(\d+)\s+(.*)$")  # tied riders share a rank such as 11.5
HEAD = re.compile(r"TRON game (\d+) \| seed (\d+) \| .*? \| (\d+) ms/move \| played (\S+)")


def parse_game(path):
    """(info, rows) of one transcript; rows are dicts with team, rank, survived, cause."""
    text = path.read_text().split("\n")
    head = HEAD.search(text[0]) if text else None
    if not head:
        return None
    rows, in_table = [], False
    for line in text[1:]:
        if line.startswith("board"):
            in_table = True
            continue
        if in_table and not line.strip():
            break
        m = ROW.match(line) if in_table else None
        if m:
            rest = m[6].strip()
            cause = re.search(r"(\(survived\)|self-crash|crashed into \S+|timeout|error.*)$", rest)
            rows.append(dict(team=m[3], rank=float(m[4]), survived=int(m[5]), cause=cause[1] if cause else ""))
    if not rows:
        return None
    info = dict(file=f"{path.parent.name}/{path.name}", date=path.parent.name, seed=int(head[2]),
                ms=int(head[3]), players=len(rows))
    return info, rows


def load(folder, since, until, min_players, ms):
    games = []
    for path in sorted(Path(folder).rglob("*.txt")):
        game = parse_game(path)
        if not game:
            continue
        info, rows = game
        if since and info["date"] < since or until and info["date"] > until:
            continue
        if info["players"] < min_players or ms and info["ms"] != ms:
            continue
        longest = max(r["survived"] for r in rows)
        for r in rows:
            r.update(info)
            r["rank16"] = 1 + 15 * (r["rank"] - 1) / (info["players"] - 1)
            r["surv_frac"] = r["survived"] / longest if longest else 0.0
        games.append((info, rows))
    return games


def summary(values):
    n = len(values)
    sd = st.pstdev(values) if n > 1 else 0.0
    return n, sum(values) / n, sd, sd / math.sqrt(n), st.median(values)


def table(rows, title, key="team"):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    print(f"\n{title}")
    print(f"{key:<28}{'n':>5} | {'rank16':>7}{'std':>6}{'se':>6}{'med':>6} | {'surv':>6}{'std':>6}{'med':>6} | {'surv_frac':>9}")
    out = sorted(groups.items(), key=lambda kv: sum(r["rank16"] for r in kv[1]) / len(kv[1]))
    for name, g in out + [("ALL", rows)]:
        n, rm, rs, re_, rmed = summary([r["rank16"] for r in g])
        _, sm, ss, _, smed = summary([r["survived"] for r in g])
        _, fm, _, _, _ = summary([r["surv_frac"] for r in g])
        print(f"{name:<28}{n:>5} | {rm:>7.2f}{rs:>6.2f}{re_:>6.2f}{rmed:>6.1f} | {sm:>6.0f}{ss:>6.0f}{smed:>6.0f} | {fm:>9.3f}")


def welch(a, b):
    """Welch t statistic and two-sided p-value (normal approximation, fine for n > 30)."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va, vb = st.variance(a), st.variance(b)
    t = (ma - mb) / math.sqrt(va / len(a) + vb / len(b))
    return t, math.erfc(abs(t) / math.sqrt(2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--since", help="first date, YYYY-MM-DD")
    parser.add_argument("--until", help="last date, YYYY-MM-DD")
    parser.add_argument("--min-players", type=int, default=14)
    parser.add_argument("--ms", type=int, help="only games with this time limit (1000 or 1500)")
    parser.add_argument("--team", help="focus team for --split / --by-week")
    parser.add_argument("--split", nargs="*", default=[], help="dates that start a new segment")
    parser.add_argument("--by-week", action="store_true")
    parser.add_argument("--csv", help="write every rider-game to this csv")
    args = parser.parse_args()

    games = load(args.folder, args.since, args.until, args.min_players, args.ms)
    rows = [r for _, g in games for r in g]
    if not rows:
        raise SystemExit("no games match")
    dates = sorted({i["date"] for i, _ in games})
    sizes = sorted({i["players"] for i, _ in games})
    print(f"{len(games)} games, {len(rows)} rider-games, {dates[0]} to {dates[-1]}, riders per game {sizes}")
    table(rows, "all games")

    if args.split:
        bounds = sorted(args.split)
        label = lambda d: next((f"from {b}" for b in reversed(bounds) if d >= b), f"before {bounds[0]}")
        for r in rows:
            r["segment"] = label(r["date"])
        table(rows, "per segment, all teams", key="segment")
        for seg in sorted({r["segment"] for r in rows}):
            table([r for r in rows if r["segment"] == seg], f"segment: {seg}")
        if args.team:
            segs = defaultdict(list)
            for r in rows:
                if r["team"] == args.team:
                    segs[r["segment"]].append(r["rank16"])
            names = sorted(segs)
            for a, b in zip(names, names[1:]):
                if len(segs[a]) > 2 and len(segs[b]) > 2:
                    t, p = welch(segs[a], segs[b])
                    print(f"\n{args.team}: rank16 {summary(segs[a])[1]:.2f} ({a}, n={len(segs[a])}) vs "
                          f"{summary(segs[b])[1]:.2f} ({b}, n={len(segs[b])}): t={t:+.2f}, p={p:.3f}")

    if args.by_week and args.team:
        weeks = defaultdict(list)
        for r in rows:
            if r["team"] == args.team:
                y, m, d = map(int, r["date"].split("-"))
                import datetime
                weeks[datetime.date(y, m, d).isocalendar()[:2]].append(r)
        print(f"\n{args.team} by ISO week")
        for k in sorted(weeks):
            n, rm, rs, re_, _ = summary([r["rank16"] for r in weeks[k]])
            print(f"{k[0]}-W{k[1]:02d}  n={n:>3}  rank16 {rm:5.2f} +- {re_:4.2f}   surv {sum(r['survived'] for r in weeks[k]) / n:6.0f}")

    if args.csv:
        fields = ["file", "date", "seed", "ms", "players", "team", "rank", "rank16", "survived", "surv_frac", "cause"]
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
