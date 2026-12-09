"""Full Rooms minimax with three opponents and depth one."""

from agents.minimax import play as minimax_play


def play(board, position, opponent_heads):
    return minimax_play(
        board, position, opponent_heads, depth=1, n_opponents=3, full_rooms=True,
    )
