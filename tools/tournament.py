import statistics, sys, time
from pathlib import Path
import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runner import play_game
from tqdm import tqdm

def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

root = Path(__file__).resolve().parent.parent
space = load(root / "agents/space.py")
territory = load(root / "agents/territory.py")
articulated = load(root / "agents/territory_articulation.py")
chambers = load(root / "agents/territory_chambers.py")
minimax = load(root / "agents/minimax/__init__.py")

agents = ([space.play, territory.play, articulated.play, chambers.play, minimax.play] * 5)[:17]

N_GAMES = 100
wins  = [0] * len(agents)
turns = []
game_times = []
move_times = {}

for g in tqdm(range(N_GAMES), desc="Games", unit="game"):
    t0 = time.perf_counter()
    alive, n_turns, _ = play_game(agents, max_turns=3000, timings=move_times, on_turn=None)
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
for i in sorted(move_times):
    ts = move_times[i]
    print(f"  P{i}: {1000 * statistics.mean(ts):.3f}  "
          f"(p95 {1000 * sorted(ts)[int(.95 * len(ts))]:.3f})")
