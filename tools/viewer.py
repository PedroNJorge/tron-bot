import colorsys
from functools import wraps

import pygame
import numpy as np
from runner import (
    new_state, step,
    _board_view, _alive, _parts,
    default_starts, N, MAX_P,
)

CELL = 6
FPS  = 30
NEON = [
    tuple(round(c * 255) for c in colorsys.hsv_to_rgb(i / MAX_P, 0.85, 1))
    for i in range(MAX_P)
]
TRAIL_NEON = [tuple(int(c * 0.55) for c in color) for color in NEON]
BG    = (  8,   2,  20)
GRID  = ( 28,  16,  52)

def init_trailmap(state):
    """int8 (128,128): -1 = no trail, k = player k's trail."""
    tm = np.full((N, N), -1, dtype=np.int8)
    for i in _alive(state):
        y, x, _ = _parts(state.players[i])
        tm[y, x] = i
    return tm

def update_trailmap(tm, state, dead):
    # Alive players' new head cells (was empty last turn).
    for i in _alive(state):
        y, x, _ = _parts(state.players[i])
        if tm[y, x] == -1:
            tm[y, x] = i
    # Dead players: paint their final cell only if unclaimed.
    # (Opponent's trail / their own trail already owns it in the collision case.)
    for i in dead:
        y, x, _ = _parts(state.players[i])
        if tm[y, x] == -1:
            tm[y, x] = i

def draw_glow(screen, cx, cy, radius, color, layers=4):
    for k in range(layers, 0, -1):
        r = max(1, radius * k // layers)
        alpha = 30 + 15 * (layers - k)
        s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*color, alpha), (r, r), r)
        screen.blit(s, (cx - r, cy - r))

def render(screen, state, trailmap, font, names):
    rgb = np.empty((N, N, 3), dtype=np.uint8)
    rgb[:]      = BG
    rgb[::4, :] = GRID
    rgb[:, ::4] = GRID

    # per-player colored trails (dimmed)
    for i in range(len(NEON)):
        mask = (trailmap == i)
        if mask.any():
            rgb[mask] = TRAIL_NEON[i]

    # heads on top (full neon)
    heads = []
    for i in _alive(state):
        y, x, _ = _parts(state.players[i])
        color = NEON[i % len(NEON)]
        rgb[y, x] = color
        heads.append((i, y, x, color))

    # blit scaled surface
    surf = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))
    surf = pygame.transform.scale(surf, (N * CELL, N * CELL))
    screen.blit(surf, (0, 0))

    # glow halos
    for _, y, x, color in heads:
        draw_glow(screen, x * CELL + CELL // 2, y * CELL + CELL // 2,
                  CELL * 4, color)

    # HUD legend
    for k, (i, _, _, color) in enumerate(heads):
        tag = font.render(f"P{i+1} {names[i]}", True, color)
        screen.blit(tag, (10, 10 + k * 22))

class HumanAgent:
    def __init__(self):
        self.next = "forward"
    def play(self, board, position, opps):
        m, self.next = self.next, "forward"
        return m

def live_game(agents, starts=None, fps=FPS):
    names = [type(a).__name__ if not callable(a) or hasattr(a, "__self__")
                 else a.__module__.rsplit(".", 1)[-1]
                 for a in agents]
    
    pygame.init()
    font = pygame.font.SysFont("Courier", 18, bold=True)
    big  = pygame.font.SysFont("Courier", 48, bold=True)

    screen = pygame.display.set_mode((N * CELL, N * CELL))
    pygame.display.set_caption("TRON")
    clock = pygame.time.Clock()

    state    = new_state(starts or default_starts(len(agents)))
    trailmap = init_trailmap(state)
    running  = True

    while running and bin(state.playern).count("1") > 1:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                for a in agents:
                    if isinstance(a, HumanAgent):
                        if   ev.key == pygame.K_LEFT:  a.next = "left"
                        elif ev.key == pygame.K_RIGHT: a.next = "right"
                        elif ev.key == pygame.K_UP:    a.next = "forward"

        if running:
            dead = step(state, agents)
            update_trailmap(trailmap, state, dead)
            render(screen, state, trailmap, font, names)
            pygame.display.flip()
            clock.tick(fps)

    pygame.display.flip()
    pygame.time.wait(2000)
    pygame.quit()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    from agents import minimax
    from agents.territory import play as territory_play
    from agents.territory_articulation import play as articulated_play
    from agents.territory_chambers import play as chambers_play
    from agents.chambers_edges_parity import play as chambers_edges_parity_play
    from agents.cnn import play as cnn_play
<<<<<<< HEAD
    from agents.minimax import play as minimax_play

    agents = ([articulated_play, chambers_edges_parity_play, cnn_play, minimax_play] * 4)[:17]
    live_game(agents)
=======
    from agents.cnn_local_global import play as cnn_local_global_play

    @wraps(minimax.play)
    def minimax_play(board, position, opponent_heads):
        return minimax.play(board, position, opponent_heads, depth=3)

    agents = [minimax_play, articulated_play, chambers_edges_parity_play, cnn_local_global_play] * 5
    live_game(agents[:17])
>>>>>>> main
