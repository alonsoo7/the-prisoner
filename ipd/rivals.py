"""Rivales sintéticos no estacionarios y métricas de ventana móvil para evaluar adaptación RL."""

from __future__ import annotations

import axelrod as axl

from ipd.mdp import ACTION_C, ACTION_D, C, D, PAYOFF


class CooperateThenDefect(axl.Player):
    """Rival no estacionario de 2 fases: coopera durante `switch_turn` rondas y luego traiciona."""

    name = "CooperateThenDefect"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "makes_use_of": set(),
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, switch_turn: int = 50):
        super().__init__()
        self.switch_turn = int(switch_turn)

    def strategy(self, opponent: axl.Player) -> axl.Action:
        return C if len(self.history) < self.switch_turn else D


class ThreePhaseRival(axl.Player):
    """Rival no estacionario de 3 fases: coopera (1..60), traiciona (61..130) y reconcilia (131+)."""

    name = "ThreePhaseRival"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "makes_use_of": set(),
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, phase1_end: int = 60, phase2_end: int = 130):
        super().__init__()
        self.phase1_end = int(phase1_end)
        self.phase2_end = int(phase2_end)

    def strategy(self, opponent: axl.Player) -> axl.Action:
        turn_idx = len(self.history)
        if turn_idx < self.phase1_end:
            return C
        if turn_idx < self.phase2_end:
            return D
        return C


def rolling_round_scores(
    my_history: list[axl.Action],
    opp_history: list[axl.Action],
    window: int = 15,
) -> list[float]:
    """Calcula el puntaje medio móvil por ronda sobre los últimos `window` turnos."""
    round_pts = [
        PAYOFF[(ACTION_C if a == C else ACTION_D, ACTION_C if o == C else ACTION_D)]
        for a, o in zip(my_history, opp_history)
    ]
    avgs: list[float] = []
    for idx in range(len(round_pts)):
        start = max(0, idx - window + 1)
        slice_pts = round_pts[start : idx + 1]
        avgs.append(sum(slice_pts) / len(slice_pts))
    return avgs
