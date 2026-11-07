import statistics, time
from pathlib import Path
import importlib.util
from runner import play_game
from tqdm import tqdm

def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

base   = load(Path("agents/baseline.py"))
greedy = load(Path("agents/greedy.py"))

agents = [base.play, greedy.play]

N_GAMES = 100
wins  = [0] * len(agents)
turns = []
game_times = []
move_times = [[] for _ in agents]

for g in tqdm(range(N_GAMES), desc="Games", unit="game"):
    t0 = time.perf_counter()
    alive, n_turns, _ = play_game(agents, max_turns=3000,
              copy_board=False, timings=None, on_turn=None)
    game_times.append(time.perf_counter() - t0)
    turns.append(n_turns)
    if len(alive) == 1:
        wins[alive[0]] += 1

print(f"Games: {N_GAMES}")
print(f"Avg turns: {statistics.mean(turns):.1f}  "
      f"(min {min(turns)}, max {max(turns)})")
print(f"Avg game time: {statistics.mean(game_times):.3f}s")
print("Win rates:")
for i, w in enumerate(wins):
    print(f"  P{i} ({agents[i].__module__}): "
          f"{w}/{N_GAMES} = {100 * w / N_GAMES:.1f}%")
print("Mean per-move time (ms):")
for i, ts in enumerate(move_times):
    if ts:
        print(f"  P{i}: {1000 * statistics.mean(ts):.3f}  "
              f"(p95 {1000 * sorted(ts)[int(.95 * len(ts))]:.3f})")