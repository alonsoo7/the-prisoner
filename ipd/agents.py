"""Evolución de Agentes para el Dilema del Prisionero Iterado (TEL-351 Agentes Inteligentes).

Este módulo concentra las seis generaciones del proyecto en una única fuente de verdad,
todas compatibles con `axelrod.Player` y con soporte opcional de trazabilidad (`record_trace`):

1. `CloudMiope` (Etapa I, Taller IV Sec. 7):
   Frecuentista miope (gamma = 0) con conteo pasivo P(O_t | s_{t-1}) y exploración alternante.
2. `RulitoBellman` (Etapa II, Taller IV Sec. 8):
   Proyección Bellman de 1 paso (gamma = 0.90) sin condicionar la transición en la acción propia A_t.
3. `ExpectimaxMarkovAgent` ("Gary", Etapa III):
   Árbol Expectimax de horizonte H = 2 (16 hojas, gamma = 0.90) con heurística terminal exacta
   basada en la Cadena de Markov inducida por Tit For Tat: V_TFT = (I - gamma P_TFT)^{-1} P_TFT R.
4. `EmpiricalPolicyAgent` ("Base CDDC", Etapa IV / Taller V Secs. 1–2):
   Política estacionaria determinista pi_0 = CDDC (Win-Stay, Lose-Shift) obtenida offline al
   resolver Bellman sobre la matriz empírica 8x4 T_0 (173,130 transiciones).
5. `ForgettingTransitionRLAgent` ("Mitcha", Etapa V / Taller V Secs. 3–4):
   Aprendizaje por Refuerzo Online sobre la matriz 8x4 con ancla previa n_0 = 2.0, contador
   efectivo con olvido exponencial n_k = lambda * n_{k-1} + 1 (eta_k = 1 / n_k) y replanificación
   exacta por Value Iteration en cada turno.
6. `SafeUCBForgettingRLAgent` ("Jacinto", Etapa VI / Taller VI):
   Extensión híbrida de Mitcha con exploración UCB y compuerta de seguridad (Safe Exploration Gate)
   que protege el ciclo cooperativo en CC cuando P_t(O_t = C | CC, C) >= safe_cc_threshold.
"""

from __future__ import annotations

import math
from typing import Any

import axelrod as axl
import numpy as np

from ipd.mdp import (
    ACTION_C,
    ACTION_D,
    C,
    D,
    STATE_MAP,
    STATES_TUP,
    UNIFORM_PRIOR_P,
    BellmanResult,
    build_mdp_transition_matrix,
    solve_bellman,
)

_DETERMINISTIC_CLASSIFIER = {
    "memory_depth": float("inf"),
    "stochastic": False,
    "makes_use_of": set(),
    "long_run_time": False,
    "inspects_source": False,
    "manipulates_source": False,
    "manipulates_state": False,
}


# =============================================================================
# Etapa I — Cloud: Agente frecuentista miope (gamma = 0)
# =============================================================================


class CloudMiope(axl.Player):
    """Etapa I (Taller IV, Sección 7 — Cloud): frecuentista miope (gamma = 0).

    Alterna jugadas (C, D, C, D...) durante `exploration_turns`, acumula conteos pasivos
    P(O_t = C | s_{t-1}) y maximiza el pago inmediato E[R_t]. Colapsa a traición porque
    E[D] = 4p + 1 > 3p = E[C] para todo p en [0, 1].
    """

    name = "1. Cloud (Miope g=0)"
    classifier = dict(_DETERMINISTIC_CLASSIFIER)

    def __init__(
        self,
        exploration_turns: int = 10,
        player_name: str | None = None,
        record_trace: bool = False,
    ):
        super().__init__()
        self.exploration_turns = int(exploration_turns)
        self.record_trace = bool(record_trace)
        if player_name is not None:
            self.name = player_name
        self.reset_counts()

    def reset_counts(self) -> None:
        self.counts: dict[tuple[axl.Action, axl.Action], dict[axl.Action, int]] = {
            s: {C: 0, D: 0} for s in STATES_TUP
        }
        self.prev_state: tuple[axl.Action, axl.Action] | None = None
        self.trace_log: list[dict[str, Any]] = []

    def reset(self) -> None:
        super().reset()
        self.reset_counts()

    def _p_vec(self) -> list[float]:
        probs: list[float] = []
        for s in STATES_TUP:
            tot = self.counts[s][C] + self.counts[s][D]
            probs.append((self.counts[s][C] / tot) if tot > 0 else 0.5)
        return probs

    def strategy(self, opponent: axl.Player) -> axl.Action:
        t = len(self.history)
        if t == 0:
            self.reset_counts()
            if self.record_trace:
                self.trace_log.append(
                    {
                        "kind": "cloud",
                        "p_state": self._p_vec(),
                        "q_c": 1.5,
                        "q_d": 3.0,
                        "delta_q_state": [-1.5] * 4,
                        "policy": [ACTION_C, ACTION_C, ACTION_C, ACTION_C],
                        "phase": "apertura",
                    }
                )
            return C

        curr = (self.history[-1], opponent.history[-1])
        if self.prev_state is not None:
            self.counts[self.prev_state][opponent.history[-1]] += 1
        self.prev_state = curr

        p_vec = self._p_vec()
        tot = self.counts[curr][C] + self.counts[curr][D]
        p_c = (self.counts[curr][C] / tot) if tot > 0 else 0.5
        q_c = 3.0 * p_c
        q_d = 4.0 * p_c + 1.0

        if t < self.exploration_turns:
            act = C if t % 2 == 0 else D
            phase = "exploracion"
        else:
            act = C if q_c >= q_d else D
            phase = "explotacion_miope"

        if self.record_trace:
            dq = [3.0 * p - (4.0 * p + 1.0) for p in p_vec]
            pol = [ACTION_C if d >= 0.0 else ACTION_D for d in dq]
            self.trace_log.append(
                {
                    "kind": "cloud",
                    "p_state": p_vec,
                    "q_c": float(q_c),
                    "q_d": float(q_d),
                    "delta_q_state": [float(d) for d in dq],
                    "policy": pol,
                    "phase": phase,
                }
            )
        return act


# =============================================================================
# Etapa II — Rulito: Proyección Bellman de 1 paso sin condicionar en A_t
# =============================================================================


class RulitoBellman(axl.Player):
    """Etapa II (Taller IV, Sección 8 — Rulito): Lookahead de 1 paso (gamma = 0.90).

    Introduce factor de descuento gamma > 0, pero mantiene exploración forzada inicial
    (traicionando en t=2 frente a rivales vengativos) y estima P(O_t | s_{t-1}) sin
    condicionar en su propia acción A_t.
    """

    name = "2. Rulito (1-Step g=0.90)"
    classifier = dict(_DETERMINISTIC_CLASSIFIER)

    def __init__(
        self,
        gamma: float = 0.90,
        exploration_turns: int = 10,
        player_name: str | None = None,
        record_trace: bool = False,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.exploration_turns = int(exploration_turns)
        self.record_trace = bool(record_trace)
        if player_name is not None:
            self.name = player_name
        self.reset_counts()

    def reset_counts(self) -> None:
        self.counts: dict[tuple[axl.Action, axl.Action], dict[axl.Action, int]] = {
            s: {C: 0, D: 0} for s in STATES_TUP
        }
        self.prev_state: tuple[axl.Action, axl.Action] | None = None
        self.trace_log: list[dict[str, Any]] = []

    def reset(self) -> None:
        super().reset()
        self.reset_counts()

    def _p_coop(self, s: tuple[axl.Action, axl.Action]) -> float:
        tot = self.counts[s][C] + self.counts[s][D]
        return (self.counts[s][C] / tot) if tot > 0 else 0.5

    def _q_pair(self, s: tuple[axl.Action, axl.Action]) -> tuple[float, float]:
        p_c = self._p_coop(s)
        p_d = 1.0 - p_c
        v_next = {st: 4.0 * self._p_coop(st) + 1.0 for st in STATES_TUP}
        q_c = p_c * (3.0 + self.gamma * v_next[(C, C)]) + p_d * (0.0 + self.gamma * v_next[(C, D)])
        q_d = p_c * (5.0 + self.gamma * v_next[(D, C)]) + p_d * (1.0 + self.gamma * v_next[(D, D)])
        return float(q_c), float(q_d)

    def strategy(self, opponent: axl.Player) -> axl.Action:
        t = len(self.history)
        if t == 0:
            self.reset_counts()
            if self.record_trace:
                self.trace_log.append(
                    {
                        "kind": "rulito",
                        "p_state": [0.5, 0.5, 0.5, 0.5],
                        "q_c": 4.2,
                        "q_d": 5.7,
                        "delta_q_state": [-1.5] * 4,
                        "policy": [ACTION_D] * 4,
                        "phase": "apertura",
                    }
                )
            return C

        curr = (self.history[-1], opponent.history[-1])
        if self.prev_state is not None:
            self.counts[self.prev_state][opponent.history[-1]] += 1
        self.prev_state = curr

        q_c, q_d = self._q_pair(curr)
        if t < self.exploration_turns:
            act = C if t % 2 == 0 else D
            phase = "exploracion"
        else:
            act = C if q_c >= q_d else D
            phase = "lookahead_1step"

        if self.record_trace:
            p_vec = [self._p_coop(s) for s in STATES_TUP]
            dqs: list[float] = []
            pol: list[int] = []
            for st in STATES_TUP:
                qc_s, qd_s = self._q_pair(st)
                dqs.append(float(qc_s - qd_s))
                pol.append(ACTION_C if qc_s >= qd_s else ACTION_D)
            self.trace_log.append(
                {
                    "kind": "rulito",
                    "p_state": p_vec,
                    "q_c": q_c,
                    "q_d": q_d,
                    "delta_q_state": dqs,
                    "policy": pol,
                    "phase": phase,
                }
            )
        return act


# =============================================================================
# Etapa III — Gary: Búsqueda Expectimax + Cierre de Cadena de Markov
# =============================================================================


class ExpectimaxMarkovAgent(axl.Player):
    """Etapa III ("Gary"): Árbol Expectimax (H = 2, gamma = 0.90, 16 hojas) con cierre Markov.

    Estima en línea el vector empírico de cooperación del rival E[s] en los 4 estados y
    evalúa las hojas del árbol mediante la solución cerrada de Bellman bajo política TFT:
        V_TFT = (I - gamma * P_TFT)^{-1} * P_TFT * R.
    """

    name = "3. Expectimax H=2 + Markov"
    classifier = dict(_DETERMINISTIC_CLASSIFIER)
    R_VEC = np.array([3.0, 0.0, 5.0, 1.0], dtype=np.float64)

    def __init__(
        self,
        horizon: int = 2,
        gamma: float = 0.90,
        use_markov_leaves: bool = True,
        player_name: str | None = None,
        record_trace: bool = False,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.use_markov_leaves = bool(use_markov_leaves)
        self.record_trace = bool(record_trace)
        if player_name is not None:
            self.name = player_name
        self.reset_learning()

    def reset_learning(self) -> None:
        self.counts: dict[tuple[axl.Action, axl.Action], dict[axl.Action, int]] = {
            s: {C: 0, D: 0} for s in STATES_TUP
        }
        self.last_state: tuple[axl.Action, axl.Action] | None = None
        self.prev_state: tuple[axl.Action, axl.Action] | None = None
        self.trace_log: list[dict[str, Any]] = []

    def reset(self) -> None:
        super().reset()
        self.reset_learning()

    def get_strategy_vector_E(self) -> dict[tuple[axl.Action, axl.Action], float]:
        """Retorna las probabilidades empíricas E[s] = P(O_t = C | s_{t-1} = s)."""
        e_vec: dict[tuple[axl.Action, axl.Action], float] = {}
        for s in STATES_TUP:
            n_c = self.counts[s][C]
            n_d = self.counts[s][D]
            total = n_c + n_d
            e_vec[s] = (n_c / total) if total > 0 else 0.0
        return e_vec

    def observe_and_update_E(self, opponent: axl.Player) -> None:
        if not self.history or not opponent.history:
            return
        current_obs = (self.history[-1], opponent.history[-1])
        opp_response = opponent.history[-1]
        bucket = self.last_state if self.last_state is not None else (C, C)
        self.counts[bucket][opp_response] += 1
        self.last_state = current_obs
        self.prev_state = current_obs

    def build_markov_transition_matrix(self, e_vec: dict) -> np.ndarray:
        """Matriz de transición 4x4 inducida al responder con Tit For Tat frente a E[s]."""
        p_cc, p_cd, p_dc, p_dd = e_vec[(C, C)], e_vec[(C, D)], e_vec[(D, C)], e_vec[(D, D)]
        return np.array(
            [
                [p_cc, 1.0 - p_cc, 0.0, 0.0],
                [0.0, 0.0, p_cd, 1.0 - p_cd],
                [p_dc, 1.0 - p_dc, 0.0, 0.0],
                [0.0, 0.0, p_dd, 1.0 - p_dd],
            ],
            dtype=np.float64,
        )

    def solve_bellman_markov_leaves(self, e_vec: dict) -> tuple[dict, list[float]]:
        """Resuelve el valor estacionario descontado en las hojas del árbol Expectimax."""
        if not self.use_markov_leaves:
            zeros = {s: 0.0 for s in STATES_TUP}
            return zeros, [0.0, 0.0, 0.0, 0.0]
        p_mat = self.build_markov_transition_matrix(e_vec)
        lhs = np.eye(4, dtype=np.float64) - self.gamma * p_mat
        v_markov = np.linalg.solve(lhs, p_mat @ self.R_VEC)
        gamma_h = self.gamma**self.horizon
        leaf_h = {STATES_TUP[i]: float(gamma_h * v_markov[i]) for i in range(4)}
        return leaf_h, [float(x) for x in v_markov]

    def _expectimax_a_star(
        self,
        depth: int,
        current_state: tuple[axl.Action, axl.Action],
        g_accum: float,
        discount_step: float,
        e_vec: dict,
        leaf_h: dict,
    ) -> float:
        if depth == self.horizon:
            if self.use_markov_leaves:
                return (1.0 - self.gamma) * (g_accum + leaf_h[current_state])
            norm_denom = (1.0 - self.gamma**self.horizon) / (1.0 - self.gamma)
            return g_accum / norm_denom

        p_c = e_vec[current_state]
        p_d = 1.0 - p_c
        next_disc = discount_step * self.gamma

        val_cc = self._expectimax_a_star(depth + 1, (C, C), g_accum + discount_step * 3.0, next_disc, e_vec, leaf_h)
        val_cd = self._expectimax_a_star(depth + 1, (C, D), g_accum + discount_step * 0.0, next_disc, e_vec, leaf_h)
        exp_c = p_c * val_cc + p_d * val_cd

        val_dc = self._expectimax_a_star(depth + 1, (D, C), g_accum + discount_step * 5.0, next_disc, e_vec, leaf_h)
        val_dd = self._expectimax_a_star(depth + 1, (D, D), g_accum + discount_step * 1.0, next_disc, e_vec, leaf_h)
        exp_d = p_c * val_dc + p_d * val_dd

        return exp_c if exp_c >= exp_d else exp_d

    def _evaluate_root_detailed(self, state, e_vec: dict, leaf_h: dict) -> dict[str, Any]:
        p_c = float(e_vec[state])
        p_d = 1.0 - p_c
        val_cc = float(self._expectimax_a_star(1, (C, C), 3.0, self.gamma, e_vec, leaf_h))
        val_cd = float(self._expectimax_a_star(1, (C, D), 0.0, self.gamma, e_vec, leaf_h))
        val_dc = float(self._expectimax_a_star(1, (D, C), 5.0, self.gamma, e_vec, leaf_h))
        val_dd = float(self._expectimax_a_star(1, (D, D), 1.0, self.gamma, e_vec, leaf_h))
        f_c = p_c * val_cc + p_d * val_cd
        f_d = p_c * val_dc + p_d * val_dd
        return {
            "p_c": round(p_c, 4),
            "p_d": round(p_d, 4),
            "val_cc": round(val_cc, 4),
            "val_cd": round(val_cd, 4),
            "val_dc": round(val_dc, 4),
            "val_dd": round(val_dd, 4),
            "f_c": round(float(f_c), 4),
            "f_d": round(float(f_d), 4),
        }

    def _evaluate_root(self, state, e_vec: dict, leaf_h: dict) -> tuple[float, float]:
        det = self._evaluate_root_detailed(state, e_vec, leaf_h)
        return det["f_c"], det["f_d"]

    def _build_h2_tree_snapshot(self, state, e_vec: dict, leaf_h: dict) -> dict[str, Any]:
        """Construye la instantánea explícita del árbol Expectimax H=2 (raíz -> 4 nodos -> 16 hojas)."""
        st_lbl = lambda tup: f"{tup[0].name}{tup[1].name}"
        r_map = {(C, C): 3.0, (C, D): 0.0, (D, C): 5.0, (D, D): 1.0}
        p0 = float(e_vec[state])
        norm = (
            (1.0 - self.gamma)
            if self.use_markov_leaves
            else (1.0 - self.gamma) / max(1e-9, 1.0 - self.gamma**2)
        )

        level1_nodes = []
        for s1 in STATES_TUP:
            r1 = r_map[s1]
            p1 = float(e_vec[s1])
            leaves = []
            f_exact = []
            for s2 in STATES_TUP:
                r2 = r_map[s2]
                g_val = r1 + self.gamma * r2
                h_val = float(leaf_h[s2]) if self.use_markov_leaves else 0.0
                f_val = norm * (g_val + h_val)
                f_exact.append(f_val)
                leaves.append(
                    {
                        "s2": st_lbl(s2),
                        "g": round(float(g_val), 2),
                        "h": round(float(h_val), 2),
                        "f": round(float(f_val), 3),
                    }
                )
            exp_c = p1 * f_exact[0] + (1.0 - p1) * f_exact[1]
            exp_d = p1 * f_exact[2] + (1.0 - p1) * f_exact[3]
            chosen_l1 = "C" if exp_c >= exp_d else "D"
            val_l1 = exp_c if exp_c >= exp_d else exp_d
            level1_nodes.append(
                {
                    "s1": st_lbl(s1),
                    "r1": int(r1),
                    "p_c": round(p1, 3),
                    "exp_c": round(float(exp_c), 3),
                    "exp_d": round(float(exp_d), 3),
                    "chosen": chosen_l1,
                    "val": round(float(val_l1), 3),
                    "leaves": leaves,
                }
            )

        return {
            "root_state": st_lbl(state),
            "p_c": round(p0, 3),
            "level1": level1_nodes,
        }

    def _snapshot_counts(self) -> list[list[int]]:
        return [[int(self.counts[s][C]), int(self.counts[s][D])] for s in STATES_TUP]

    def strategy(self, opponent: axl.Player) -> axl.Action:
        if len(self.history) == 0:
            self.reset_learning()
            if self.record_trace:
                self.trace_log.append(
                    {
                        "kind": "gary",
                        "turn": 1,
                        "is_opening": True,
                        "current_state": None,
                        "updated_state": None,
                        "opp_observed": None,
                        "counts": self._snapshot_counts(),
                        "E": [0.0, 0.0, 0.0, 0.0],
                        "v_markov": [0.0, 0.0, 0.0, 0.0],
                        "leaf_h": [0.0, 0.0, 0.0, 0.0],
                        "p_c": 0.0,
                        "p_d": 1.0,
                        "val_cc": 3.0,
                        "val_cd": 0.0,
                        "val_dc": 5.0,
                        "val_dd": 1.0,
                        "f_c": 3.0,
                        "f_d": 1.0,
                        "chosen": "C",
                        "delta_q_state": [2.0, 0.0, 0.0, 0.0],
                        "policy": [ACTION_C, ACTION_D, ACTION_C, ACTION_D],
                    }
                )
            return C

        prev_before_obs = self.last_state
        opp_resp = opponent.history[-1]
        updated_bucket = prev_before_obs if prev_before_obs is not None else (C, C)
        self.observe_and_update_E(opponent)
        e_t = self.get_strategy_vector_E()
        leaf_h, v_markov = self.solve_bellman_markov_leaves(e_t)
        root_det = self._evaluate_root_detailed(self.last_state, e_t, leaf_h)
        f_c, f_d = root_det["f_c"], root_det["f_d"]
        chosen = C if f_c >= f_d else D

        if self.record_trace:
            dqs: list[float] = []
            pol: list[int] = []
            for st in STATES_TUP:
                fc_s, fd_s = self._evaluate_root(st, e_t, leaf_h)
                dqs.append(round(float(fc_s - fd_s), 4))
                pol.append(ACTION_C if fc_s >= fd_s else ACTION_D)
            st_lbl = lambda tup: f"{tup[0].name}{tup[1].name}" if tup is not None else None
            tree_h2 = (
                self._build_h2_tree_snapshot(self.last_state, e_t, leaf_h)
                if self.horizon == 2
                else None
            )
            self.trace_log.append(
                {
                    "kind": "gary",
                    "turn": len(self.history) + 1,
                    "is_opening": False,
                    "current_state": st_lbl(self.last_state),
                    "updated_state": st_lbl(updated_bucket),
                    "opp_observed": opp_resp.name,
                    "counts": self._snapshot_counts(),
                    "E": [round(float(e_t[s]), 4) for s in STATES_TUP],
                    "v_markov": [round(float(v), 4) for v in v_markov],
                    "leaf_h": [round(float(leaf_h[s]), 4) for s in STATES_TUP],
                    "p_c": root_det["p_c"],
                    "p_d": root_det["p_d"],
                    "val_cc": root_det["val_cc"],
                    "val_cd": root_det["val_cd"],
                    "val_dc": root_det["val_dc"],
                    "val_dd": root_det["val_dd"],
                    "f_c": f_c,
                    "f_d": f_d,
                    "chosen": chosen.name,
                    "delta_q_state": dqs,
                    "policy": pol,
                    "tree_h2": tree_h2,
                }
            )
        return chosen


# =============================================================================
# Etapa IV — Base CDDC: Política estacionaria fija desde T_0 + Bellman
# =============================================================================


class EmpiricalPolicyAgent(axl.Player):
    """Etapa IV (Taller V, Secciones 1–2): Agente Base sin aprendizaje en línea.

    Aplica la política determinista fija pi_0 = [C, D, D, C] (CDDC / Win-Stay, Lose-Shift)
    obtenida offline al resolver Bellman (gamma = 0.90) sobre T_0 (173,130 transiciones).
    """

    name = "Etapa 1: Politica Fija (Tabla Frecuencias)"
    classifier = {
        **_DETERMINISTIC_CLASSIFIER,
        "memory_depth": 1,
    }

    def __init__(self, policy: list[int], player_name: str | None = None):
        super().__init__()
        self.policy = list(policy)
        if player_name is not None:
            self.name = player_name

    def strategy(self, opponent: axl.Player) -> axl.Action:
        """Abre cooperando en t=1 (Nice) y desde t >= 2 aplica pi_0[s_{t-1}]."""
        if not self.history:
            return C
        current_s = STATE_MAP[(self.history[-1], opponent.history[-1])]
        return C if self.policy[current_s] == ACTION_C else D


# =============================================================================
# Etapa V — Mitcha: RL Online MDP 8x4 con contador efectivo y factor de olvido
# =============================================================================


class ForgettingTransitionRLAgent(axl.Player):
    """Etapa V ("Mitcha", Taller V Secciones 3–4): RL Online sobre matriz MDP 8x4 con olvido.

    Dinámica de actualización por enfrentamiento:
    - En t = 1 (`not self.history`), invoca `reset_model()` restaurando (T_0, n_0 = 2.0) para
      evitar contaminación cruzada entre distintos rivales de un torneo, y abre cooperando.
    - En t >= 3 (`len(self.history) >= 2`), procesa la transición cerrada (s_{t-2}, A_{t-1}) -> O_{t-1}:
          n_k(s, a) = lambda * n_{k-1}(s, a) + 1,      eta_k = 1 / n_k(s, a)
          T_k[(s, a), s'] = (1 - eta_k) * T_{k-1}[(s, a), s'] + eta_k * I(s' = s_next)
    - Replanifica pi_t mediante Value Iteration exacto (||Delta V||_inf <= 1e-6).
    - Con `forgetting_factor=1.0` reproduce el aprendizaje acumulativo sin olvido.
    """

    name = "RL Online: Matriz Incremental (Olvido)"
    classifier = dict(_DETERMINISTIC_CLASSIFIER)

    def __init__(
        self,
        prior_p: dict[tuple[int, int], float] | None = None,
        gamma: float = 0.90,
        initial_count: float = 2.0,
        forgetting_factor: float = 0.90,
        bellman_tol: float = 1e-6,
        bellman_max_iter: int = 2000,
        player_name: str | None = None,
        record_trace: bool = False,
    ):
        if not (0.0 <= forgetting_factor <= 1.0):
            raise ValueError(f"forgetting_factor must be in [0.0, 1.0], got {forgetting_factor}")
        if initial_count < 0.0:
            raise ValueError(f"initial_count must be >= 0.0, got {initial_count}")

        super().__init__()
        self.prior_p = dict(prior_p) if prior_p is not None else dict(UNIFORM_PRIOR_P)
        self.gamma = float(gamma)
        self.initial_count = float(initial_count)
        self.forgetting_factor = float(forgetting_factor)
        self.bellman_tol = float(bellman_tol)
        self.bellman_max_iter = int(bellman_max_iter)
        self.record_trace = bool(record_trace)
        if player_name is not None:
            self.name = player_name

        self.effective_counts: dict[tuple[int, int], float] = {}
        self.mdp_transitions: dict[tuple[int, int], dict[int, float]] = {}
        self.last_eta: dict[tuple[int, int], float] = {}
        self.last_bellman: BellmanResult | None = None
        self.trace_log: list[dict[str, Any]] = []
        self.reset_model()

    def reset_model(self) -> None:
        """Restaura la matriz 8x4 al prior poblacional T_0 y los contadores efectivos a n_0."""
        self.mdp_transitions = build_mdp_transition_matrix(self.prior_p)
        self.effective_counts = {k: self.initial_count for k in self.prior_p}
        self.last_eta = {k: 0.0 for k in self.prior_p}
        self.last_bellman = None
        self.trace_log = []

    def reset(self) -> None:
        super().reset()
        self.reset_model()

    def current_transition_probs(self) -> dict[tuple[int, int], float]:
        """Extrae las 8 probabilidades P_t(O_t = C | s, a) desde la matriz 8x4 activa."""
        return {
            (s, a): self.mdp_transitions[(s, a)][0 if a == ACTION_C else 2]
            for (s, a) in self.prior_p
        }

    def _update_model(self, prev_s: int, act_idx: int, opp_last_move: axl.Action) -> None:
        """Actualiza n_k = lambda * n_{k-1} + 1 y la fila observada con paso eta_k = 1 / n_k."""
        key = (prev_s, act_idx)
        self.effective_counts[key] = self.forgetting_factor * self.effective_counts[key] + 1.0
        eta = 1.0 / self.effective_counts[key]
        self.last_eta[key] = eta

        my_last_action = C if act_idx == ACTION_C else D
        next_s = STATE_MAP[(my_last_action, opp_last_move)]
        row = self.mdp_transitions[key]
        for s_idx in range(4):
            target = 1.0 if s_idx == next_s else 0.0
            row[s_idx] = (1.0 - eta) * row[s_idx] + eta * target

    def _solve_and_maybe_record(self) -> BellmanResult:
        """Resuelve Bellman sobre T_t y almacena instantánea si `record_trace=True`."""
        p_t = self.current_transition_probs()
        bellman = solve_bellman(
            p_t,
            gamma=self.gamma,
            tol=self.bellman_tol,
            max_iter=self.bellman_max_iter,
        )
        self.last_bellman = bellman
        if self.record_trace:
            self.trace_log.append(
                {
                    "probs": p_t,
                    "delta_q": list(bellman.delta_q),
                    "policy": list(bellman.policy),
                    "effective_counts": dict(self.effective_counts),
                    "etas": dict(self.last_eta),
                    "iterations": bellman.iterations,
                }
            )
        return bellman

    def strategy(self, opponent: axl.Player) -> axl.Action:
        if not self.history:
            self.reset_model()
            if self.record_trace:
                self._solve_and_maybe_record()
            return C

        if len(self.history) >= 2:
            prev_s = STATE_MAP[(self.history[-2], opponent.history[-2])]
            act_idx = ACTION_C if self.history[-1] == C else ACTION_D
            self._update_model(prev_s, act_idx, opponent.history[-1])

        bellman = self._solve_and_maybe_record()
        current_s = STATE_MAP[(self.history[-1], opponent.history[-1])]
        return C if bellman.policy[current_s] == ACTION_C else D


# =============================================================================
# Etapa VI — Jacinto: RL con Olvido + Exploración Segura UCB (Taller VI)
# =============================================================================


class SafeUCBForgettingRLAgent(ForgettingTransitionRLAgent):
    """Etapa VI ("Jacinto", Taller VI): RL con olvido + compuerta de exploración segura UCB.

    Combina la actualización incremental de Mitcha con bonos de exploración Upper Confidence
    Bound (UCB) en estados fuera de cooperación mutua estable, protegiendo el estado CC cuando
    P_t(O_t = C | CC, C) >= `safe_cc_threshold` para no romper alianzas con rivales vengativos.
    """

    name = "6. Jacinto (RL + Safe UCB)"

    def __init__(
        self,
        prior_p: dict[tuple[int, int], float] | None = None,
        gamma: float = 0.90,
        initial_count: float = 2.0,
        forgetting_factor: float = 0.90,
        ucb_c: float = 1.5,
        safe_cc_threshold: float = 0.85,
        bellman_tol: float = 1e-6,
        bellman_max_iter: int = 2000,
        player_name: str | None = None,
        record_trace: bool = False,
    ):
        self.ucb_c = float(ucb_c)
        self.safe_cc_threshold = float(safe_cc_threshold)
        self.visit_counts: dict[tuple[int, int], int] = {}
        super().__init__(
            prior_p=prior_p,
            gamma=gamma,
            initial_count=initial_count,
            forgetting_factor=forgetting_factor,
            bellman_tol=bellman_tol,
            bellman_max_iter=bellman_max_iter,
            player_name=player_name,
            record_trace=record_trace,
        )

    def reset_model(self) -> None:
        super().reset_model()
        self.visit_counts = {k: 0 for k in self.prior_p}

    def _update_model(self, prev_s: int, act_idx: int, opp_last_move: axl.Action) -> None:
        super()._update_model(prev_s, act_idx, opp_last_move)
        self.visit_counts[(prev_s, act_idx)] += 1

    def strategy(self, opponent: axl.Player) -> axl.Action:
        if not self.history:
            self.reset_model()
            if self.record_trace:
                self._solve_and_maybe_record()
            return C

        if len(self.history) >= 2:
            prev_s = STATE_MAP[(self.history[-2], opponent.history[-2])]
            act_idx = ACTION_C if self.history[-1] == C else ACTION_D
            self._update_model(prev_s, act_idx, opponent.history[-1])

        bellman = self._solve_and_maybe_record()
        current_s = STATE_MAP[(self.history[-1], opponent.history[-1])]

        # Compuerta de exploración segura: jamás romper cooperación mutua estable en CC.
        if (
            current_s == 0
            and self.current_transition_probs()[(0, ACTION_C)] >= self.safe_cc_threshold
        ):
            return C if bellman.policy[current_s] == ACTION_C else D

        t = len(self.history) + 1
        q_c = bellman.q_values[(current_s, ACTION_C)] + self.ucb_c * math.sqrt(
            math.log(t + 1.0) / (1.0 + self.visit_counts[(current_s, ACTION_C)])
        )
        q_d = bellman.q_values[(current_s, ACTION_D)] + self.ucb_c * math.sqrt(
            math.log(t + 1.0) / (1.0 + self.visit_counts[(current_s, ACTION_D)])
        )
        return C if q_c >= q_d else D
