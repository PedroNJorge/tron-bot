"""voronoi_bot with the "hybrid" strategy (see agents/voronoi_bot.py)."""

from agents.voronoi_bot import TARGET_BONUS, decide


def play(board, position, opponent_heads):
    return decide(board, position, opponent_heads, "hybrid", TARGET_BONUS)
