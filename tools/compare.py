"""Compare bench.py --json runs on the same seeds.

    python tools/compare.py control.json variant1.json [variant2.json ...]

The first file is the reference. For each other file it prints the mean candidate rank, the paired
difference to the reference over the games both played (same seeds, so much less noisy than comparing
two averages), a 95% interval, and how many candidate rides finished in the top 4 / bottom 4.
Lower rank is better: a negative difference means the variant beat the reference.
"""
import json
import math
import statistics as st
import sys


def load(path):
    return {r["seed"]: r for r in json.load(open(path))}


def mean_rank(game):
    return sum(game["cand_rank"]) / len(game["cand_rank"])


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref = load(sys.argv[1])
    print(f"{'run':32s} {'mean rank':>9s} {'diff vs ref':>16s} {'top4':>5s} {'bot4':>5s}  games")
    for path in sys.argv[1:]:
        run = load(path)
        seeds = sorted(set(run) & set(ref))
        ranks = [x for s in seeds for x in run[s]["cand_rank"]]
        diffs = [mean_rank(run[s]) - mean_rank(ref[s]) for s in seeds]
        if path == sys.argv[1] or len(diffs) < 2:
            diff = "(reference)"
        else:
            half = 1.96 * st.stdev(diffs) / math.sqrt(len(diffs))
            verdict = "better" if st.mean(diffs) + half < 0 else "worse" if st.mean(diffs) - half > 0 else "no difference"
            diff = f"{st.mean(diffs):+.2f} ± {half:.2f} {verdict}"
        print(f"{path.split('/')[-1]:32s} {st.mean(ranks):9.2f} {diff:>16s} {sum(r <= 4 for r in ranks):5d} "
              f"{sum(r >= 13 for r in ranks):5d}  {len(seeds)}")


main()