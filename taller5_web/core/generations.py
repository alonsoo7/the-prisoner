"""Constructores de estrategias personalizadas, sandbox AST y plantillas para el laboratorio web.

Las 6 generaciones principales del proyecto viven en `ipd.agents` y se reexportan aquí por
conveniencia para el motor web (`engine.py`).
"""

from __future__ import annotations

import ast
import functools
import math
import random
import sys
from pathlib import Path
from typing import Any

import axelrod as axl
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ipd.agents import (
    CloudMiope,
    EmpiricalPolicyAgent,
    ExpectimaxMarkovAgent,
    ForgettingTransitionRLAgent,
    RulitoBellman,
    SafeUCBForgettingRLAgent,
)
from ipd.mdp import (
    ACTION_C,
    ACTION_D,
    ACTIONS,
    C,
    D,
    PAYOFF,
    STATE_MAP,
    STATES,
    STATES_TUP,
    UNIFORM_PRIOR_P,
    build_mdp_transition_matrix,
    solve_bellman,
)
from ipd.rivals import CooperateThenDefect, ThreePhaseRival


class CustomMemory1Agent(axl.Player):
    """Estrategia Memoria-1 configurable visualmente (determinista o estocástica)."""

    name = "Custom Memory-1"
    classifier = {
        "memory_depth": 1,
        "stochastic": True,
        "makes_use_of": set(),
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(
        self,
        first_move: str = "C",
        probs: list[float] | None = None,
        player_name: str = "Custom Memory-1",
    ):
        super().__init__()
        self.first_move = "C" if str(first_move).upper() == "C" else "D"
        self.probs = [float(x) for x in (probs or [1.0, 0.0, 1.0, 0.0])]
        self.name = player_name
        self.classifier = dict(self.classifier)
        self.classifier["stochastic"] = any(0.0 < p < 1.0 for p in self.probs)

    def strategy(self, opponent: axl.Player) -> axl.Action:
        if not self.history:
            return C if self.first_move == "C" else D
        s_idx = STATE_MAP[(self.history[-1], opponent.history[-1])]
        p = self.probs[s_idx]
        if p >= 1.0:
            return C
        if p <= 0.0:
            return D
        return C if self._random.random() < p else D


class CustomPhaseRival(axl.Player):
    """Rival no estacionario configurable por fases arbitrarias."""

    name = "Custom Phase Rival"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": True,
        "makes_use_of": set(),
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(
        self,
        phases: list[dict[str, Any]] | None = None,
        player_name: str = "Custom Phase Rival",
    ):
        super().__init__()
        self.phases = list(
            phases
            or [
                {"until": 60, "mode": "C"},
                {"until": 130, "mode": "D"},
                {"until": 200, "mode": "C"},
            ]
        )
        self.name = player_name
        self._grudge = False
        is_st = any(p.get("mode") in ("Random", "Joss") for p in self.phases)
        self.classifier = dict(self.classifier)
        self.classifier["stochastic"] = is_st

    def reset(self) -> None:
        super().reset()
        self._grudge = False

    def strategy(self, opponent: axl.Player) -> axl.Action:
        t = len(self.history) + 1
        mode = self.phases[-1].get("mode", "C")
        for seg in self.phases:
            if t <= int(seg.get("until", 200)):
                mode = seg.get("mode", "C")
                break
        if opponent.history and opponent.history[-1] == D:
            self._grudge = True

        if mode == "C":
            return C
        if mode == "D":
            return D
        if mode == "Alternator":
            return C if (t % 2 == 1) else D
        if mode == "TFT":
            return C if not opponent.history else opponent.history[-1]
        if mode == "WSLS":
            if not self.history:
                return C
            return C if self.history[-1] == opponent.history[-1] else D
        if mode == "Grudger":
            return D if self._grudge else C
        if mode == "Random":
            return C if self._random.random() < 0.5 else D
        if mode == "Joss":
            if not opponent.history:
                return C
            if opponent.history[-1] == D:
                return D
            return D if self._random.random() < 0.1 else C
        return C


def compile_custom_python_strategy(
    code: str,
    display_name: str | None = None,
) -> tuple[type[axl.Player], str]:
    """Compila código Python enviado por el usuario buscando una subclase de `axelrod.Player`.

    Valida el AST para bloquear imports y atributos internos restringidos.
    """
    if len(code) > 16384:
        raise ValueError("Código demasiado extenso (máximo 16 KB).")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Error de sintaxis en la estrategia: {exc}") from exc

    forbidden_names = {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__subclasses__",
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "breakpoint",
        "input",
        "memoryview",
        "classmethod",
        "staticmethod",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                "Los imports no están permitidos; axl, np, math y random ya están disponibles."
            )
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise ValueError(f"Identificador restringido no permitido: '{node.id}'")
        if isinstance(node, ast.Attribute):
            if node.attr in {"format", "format_map"}:
                raise ValueError(f"Método restringido no permitido: '{node.attr}'")
            if node.attr.startswith("__"):
                is_super_init = (
                    node.attr == "__init__"
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "super"
                )
                if not is_super_init:
                    raise ValueError(f"Acceso a atributo restringido no permitido: '{node.attr}'")

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "super": super,
        "isinstance": isinstance,
        "__build_class__": __build_class__,
        "Exception": Exception,
        "ValueError": ValueError,
    }

    namespace: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "custom_strategy_sandbox",
        "axl": axl,
        "Action": axl.Action,
        "Player": axl.Player,
        "C": C,
        "D": D,
        "np": np,
        "math": math,
        "random": random,
        "STATES": STATES,
        "STATE_MAP": STATE_MAP,
        "PAYOFF": PAYOFF,
        "ACTION_C": ACTION_C,
        "ACTION_D": ACTION_D,
        "ACTIONS": ACTIONS,
        "UNIFORM_PRIOR_P": UNIFORM_PRIOR_P,
        "solve_bellman": solve_bellman,
        "build_mdp_transition_matrix": build_mdp_transition_matrix,
        "EmpiricalPolicyAgent": EmpiricalPolicyAgent,
        "ForgettingTransitionRLAgent": ForgettingTransitionRLAgent,
    }

    exec(compile(code, "<custom_strategy>", "exec"), namespace)  # noqa: S102

    found_classes = [
        obj
        for obj in namespace.values()
        if isinstance(obj, type)
        and issubclass(obj, axl.Player)
        and obj not in (axl.Player, EmpiricalPolicyAgent, ForgettingTransitionRLAgent)
        and getattr(obj, "__module__", "") != "axelrod.player"
    ]
    if not found_classes:
        raise ValueError("El código debe definir al menos una clase que herede de axl.Player.")

    cls = found_classes[-1]
    inst = cls()
    final_name = display_name.strip() if display_name and display_name.strip() else str(inst.name)

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def _wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.name = final_name

    cls.__init__ = _wrapped_init
    cls.name = final_name
    return cls, final_name


PYTHON_TEMPLATES: dict[str, dict[str, str]] = {
    "tf2t_forgiving": {
        "title": "Tit For Two Tats con Perdón",
        "description": "Tolera una traición aislada y solo castiga tras dos traiciones consecutivas del rival.",
        "code": '''class MiTitForTwoTats(axl.Player):
    """Coopera salvo que el rival haya traicionado en los últimos 2 turnos."""
    name = "Mi Tit For 2 Tats"
    classifier = {"memory_depth": 2, "stochastic": False}

    def strategy(self, opponent):
        if len(opponent.history) < 2:
            return C
        if opponent.history[-1] == D and opponent.history[-2] == D:
            return D
        return C
''',
    },
    "q_learning_mem1": {
        "title": "Q-Learning Tabular (RL Model-Free)",
        "description": "Agente RL libre de modelo que aprende Q(s, a) turno a turno con tasa alpha y exploración epsilon.",
        "code": '''class MiQLearningMem1(axl.Player):
    """Q-Learning tabular sobre los 4 estados de memoria-1 {CC, CD, DC, DD}."""
    name = "Mi Q-Learning (Model-Free)"
    classifier = {"memory_depth": float("inf"), "stochastic": True}

    def __init__(self, alpha=0.25, gamma=0.90, epsilon=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self._init_q()

    def _init_q(self):
        # Inicialización optimista hacia cooperación mutua
        self.Q = {s: {C: 3.0, D: 2.5} for s in range(4)}

    def reset(self):
        super().reset()
        self._init_q()

    def strategy(self, opponent):
        if not self.history:
            return C
        curr_s = STATE_MAP[(self.history[-1], opponent.history[-1])]
        if len(self.history) >= 2:
            prev_s = STATE_MAP[(self.history[-2], opponent.history[-2])]
            a_prev = self.history[-1]
            o_prev = opponent.history[-1]
            r = PAYOFF[(ACTION_C if a_prev == C else ACTION_D,
                        ACTION_C if o_prev == C else ACTION_D)]
            best_next = max(self.Q[curr_s][C], self.Q[curr_s][D])
            self.Q[prev_s][a_prev] += self.alpha * (r + self.gamma * best_next - self.Q[prev_s][a_prev])

        if self._random.random() < self.epsilon:
            return C if self._random.random() < 0.5 else D
        return C if self.Q[curr_s][C] >= self.Q[curr_s][D] else D
''',
    },
    "grudger_forgiving": {
        "title": "Grudger con Reconciliación (k=4)",
        "description": "Castiga por 4 turnos tras una traición, luego ofrece una rama de olivo para restaurar CC.",
        "code": '''class GrudgerReconciliador(axl.Player):
    """Castiga durante k turnos tras una traición y luego intenta reconciliar."""
    name = "Grudger Reconciliador (k=4)"
    classifier = {"memory_depth": float("inf"), "stochastic": False}

    def __init__(self, punish_turns=4):
        super().__init__()
        self.punish_turns = punish_turns
        self.remaining_punish = 0

    def reset(self):
        super().reset()
        self.remaining_punish = 0

    def strategy(self, opponent):
        if not opponent.history:
            return C
        if opponent.history[-1] == D and self.remaining_punish == 0:
            self.remaining_punish = self.punish_turns
        if self.remaining_punish > 0:
            self.remaining_punish -= 1
            return D
        return C
''',
    },
    "mdp_custom_forget": {
        "title": "MDP RL Personalizado (Olvido Asimétrico)",
        "description": "Extiende el modelo MDP 8x4 del Taller 5 olvidando más rápido ante traiciones que ante cooperaciones.",
        "code": '''class RLAsimetricoMDP(axl.Player):
    """RL MDP 8x4 con olvido asimétrico: reacciona más rápido a traiciones (lam_d=0.75)."""
    name = "RL MDP Olvido Asimetrico"
    classifier = {"memory_depth": float("inf"), "stochastic": False}

    def __init__(self, gamma=0.90, n0=2.0, lam_c=0.93, lam_d=0.75):
        super().__init__()
        self.gamma = gamma
        self.n0 = n0
        self.lam_c = lam_c
        self.lam_d = lam_d
        self._init_model()

    def _init_model(self):
        # Prior empírico del Taller 5 (Tabla 1)
        self.p = {
            (0, ACTION_D): 0.8220, (0, ACTION_C): 0.9530,
            (1, ACTION_D): 0.5128, (1, ACTION_C): 0.3631,
            (2, ACTION_D): 0.4818, (2, ACTION_C): 0.3348,
            (3, ACTION_D): 0.1574, (3, ACTION_C): 0.2586,
        }
        self.n = {k: self.n0 for k in self.p}

    def reset(self):
        super().reset()
        self._init_model()

    def strategy(self, opponent):
        if not self.history:
            self._init_model()
            return C
        if len(self.history) >= 2:
            prev_s = STATE_MAP[(self.history[-2], opponent.history[-2])]
            act = ACTION_C if self.history[-1] == C else ACTION_D
            y = 1.0 if opponent.history[-1] == C else 0.0
            lam = self.lam_c if y == 1.0 else self.lam_d
            key = (prev_s, act)
            self.n[key] = lam * self.n[key] + 1.0
            eta = 1.0 / self.n[key]
            self.p[key] = (1.0 - eta) * self.p[key] + eta * y

        bellman = solve_bellman(self.p, gamma=self.gamma, tol=1e-6, max_iter=2000)
        curr_s = STATE_MAP[(self.history[-1], opponent.history[-1])]
        return C if bellman.policy[curr_s] == ACTION_C else D
''',
    },
    "prober_adaptativo": {
        "title": "Prober Inteligente (Detecta Explotables)",
        "description": "Abre con C, D, C, C: si el rival no castiga la traición del turno 2, lo explota con D; si castiga, juega TFT.",
        "code": '''class ProberInteligente(axl.Player):
    """Sondea al rival en turno 2; explota incondicionales y coopera con recíprocos."""
    name = "Prober Inteligente"
    classifier = {"memory_depth": float("inf"), "stochastic": False}

    def strategy(self, opponent):
        t = len(self.history)
        opening = [C, D, C, C]
        if t < 4:
            return opening[t]
        # Si el rival cooperó en turnos 3 y 4 pese a nuestra D en turno 2 -> explotar
        if opponent.history[2] == C and opponent.history[3] == C:
            return D
        return opponent.history[-1]
''',
    },
}

__all__ = [
    "CloudMiope",
    "CooperateThenDefect",
    "CustomMemory1Agent",
    "CustomPhaseRival",
    "EmpiricalPolicyAgent",
    "ExpectimaxMarkovAgent",
    "ForgettingTransitionRLAgent",
    "PYTHON_TEMPLATES",
    "RulitoBellman",
    "STATES_TUP",
    "SafeUCBForgettingRLAgent",
    "ThreePhaseRival",
    "compile_custom_python_strategy",
]
