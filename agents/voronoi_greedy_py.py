"""voronoi_bot with the "greedy" strategy (Python, one-ply; kept to compare with the C bot) (see agents/voronoi_bot.py)."""

from agents.voronoi_bot import TARGET_BONUS, decide


def play(board, position, opponent_heads):
    return decide(board, position, opponent_heads, "greedy", TARGET_BONUS)
