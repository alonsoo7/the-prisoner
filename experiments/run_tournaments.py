#!/usr/bin/env python3
"""Evaluación exhaustiva de las 5 generaciones en tres ecosistemas de torneos:

1. Primer Torneo de Axelrod (1980) para cada agente por separado (16 jugadores) y en conjunto,
   promediando sobre 10 semillas independientes (seeds 0..9).
2. Benchmark de Harper et al. (2017, arXiv:1707.06307) con 10 semillas frente a estrategias
   entrenadas con RL/LookerUp, Redes Neuronales, Autómatas Finitos, PSO, DBS y Zero-Determinant.
3. Mega-Torneo general sobre la biblioteca Axelrod de estrategias de tiempo corto.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import axelrod as axl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ipd.agents import (
    CloudMiope,
    EmpiricalPolicyAgent,
    ExpectimaxMarkovAgent,
    ForgettingTransitionRLAgent,
    RulitoBellman,
)
from ipd.mdp import build_training_pool, collect_frequency_table, solve_bellman

SEEDS_10: list[int] = list(range(10))

AGENT_COLORS: dict[str, str] = {
    "1. Cloud (Miope g=0)": "#d62728",
    "2. Rulito (1-Step g=0.90)": "#ef6c00",
    "3. Expectimax H=2 + Markov": "#7b3fa0",
    "4. Base MDP Fija (CDDC)": "#1565c0",
    "5. Mitcha (RL Olvido)": "#2e7d32",
}

SHORT_AGENT_LABELS: dict[str, str] = {
    "1. Cloud (Miope g=0)": ">> 1. Cloud (Miope) <<",
    "2. Rulito (1-Step g=0.90)": ">> 2. Rulito (1-Step) <<",
    "3. Expectimax H=2 + Markov": ">> 3. Gary (Expectimax) <<",
    "4. Base MDP Fija (CDDC)": ">> 4. Base Fija (CDDC) <<",
    "5. Mitcha (RL Olvido)": ">> 5. Mitcha (RL Olvido) <<",
}


def run_tournament_10_seeds(
    player_factories: list[Callable[[], axl.Player]],
    turns: int = 200,
    seeds: list[int] = SEEDS_10,
) -> list[dict]:
    """Ejecuta un torneo round-robin completo para cada semilla en `seeds`.

    Precalcula una sola vez los duelos entre pares 100% deterministas y re-simula con cada
    semilla todos los duelos donde interviene al menos un jugador estocástico.
    """
    sample_players = [f() for f in player_factories]
    n = len(sample_players)
    names = [p.name for p in sample_players]
    is_stoch = [bool(axl.Classifiers["stochastic"](p)) for p in sample_players]

    det_payoffs = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if not is_stoch[i] and not is_stoch[j]:
                p1, p2 = player_factories[i](), player_factories[j]()
                match = axl.Match((p1, p2), turns=turns, seed=0)
                match.play()
                sc = match.final_score()
                det_payoffs[i, j] = sc[0] / float(turns)
                det_payoffs[j, i] = sc[1] / float(turns)

    scores_per_seed = np.zeros((len(seeds), n), dtype=np.float64)
    ranks_per_seed = np.zeros((len(seeds), n), dtype=np.int32)

    for s_idx, seed in enumerate(seeds):
        mat = det_payoffs.copy()
        for i in range(n):
            for j in range(i + 1, n):
                if is_stoch[i] or is_stoch[j]:
                    pair_seed = seed * 10000 + i * 131 + j
                    p1, p2 = player_factories[i](), player_factories[j]()
                    match = axl.Match((p1, p2), turns=turns, seed=pair_seed)
                    match.play()
                    sc = match.final_score()
                    mat[i, j] = sc[0] / float(turns)
                    mat[j, i] = sc[1] / float(turns)

        mean_pts = mat.sum(axis=1) / float(n - 1)
        scores_per_seed[s_idx, :] = mean_pts
        for rank_pos, p_idx in enumerate(np.argsort(-mean_pts), 1):
            ranks_per_seed[s_idx, int(p_idx)] = rank_pos

    summary = []
    for i in range(n):
        sc_arr = scores_per_seed[:, i]
        rk_arr = ranks_per_seed[:, i]
        summary.append(
            {
                "name": names[i],
                "mean_score": float(np.mean(sc_arr)),
                "std_score": float(np.std(sc_arr)),
                "min_score": float(np.min(sc_arr)),
                "max_score": float(np.max(sc_arr)),
                "mean_rank": float(np.mean(rk_arr)),
                "median_rank": float(np.median(rk_arr)),
                "win_rate_pct": float(np.mean(rk_arr == 1) * 100.0),
                "top3_rate_pct": float(np.mean(rk_arr <= 3) * 100.0),
                "seed_scores": [float(x) for x in sc_arr],
                "seed_ranks": [int(x) for x in rk_arr],
            }
        )

    summary.sort(key=lambda x: x["mean_score"], reverse=True)
    for idx, item in enumerate(summary, 1):
        item["overall_rank"] = idx
    return summary


def plot_axelrod_10seeds_per_agent(
    indiv_data: dict[str, list[dict]],
    agent_factories: list[tuple[str, Callable[[], axl.Player]]],
    output_dir: Path,
) -> None:
    """Genera `fig_torneos_10seeds_5agentes.png` con los rankings por agente y distribución."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
    fig.suptitle(
        "Primer Torneo de Axelrod (1980) por Generación (Promedio ± DE sobre 10 Semillas, Seeds 0..9)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for idx, (ag_name, _) in enumerate(agent_factories):
        r_idx, c_idx = divmod(idx, 3)
        ax = axes[r_idx, c_idx]
        ranking = indiv_data[ag_name]
        ordered = ranking[::-1]
        y_pos = np.arange(len(ordered))
        means = [r["mean_score"] for r in ordered]
        stds = [r["std_score"] for r in ordered]

        colors = [
            AGENT_COLORS[ag_name]
            if r["name"] == ag_name
            else ("#f1c40f" if r["name"] == "Tit For Tat" else "#95a5a6")
            for r in ordered
        ]

        bars = ax.barh(
            y_pos,
            means,
            xerr=stds,
            color=colors,
            edgecolor="#2c3e50",
            height=0.72,
            alpha=0.92,
            capsize=2,
        )
        ax.set_yticks(y_pos)
        short_labels = [
            f"#{r['overall_rank']:2d} "
            + (SHORT_AGENT_LABELS[ag_name] if r["name"] == ag_name else r["name"].replace("First by ", ""))
            for r in ordered
        ]
        ax.set_yticklabels(short_labels, fontsize=7.6)
        for tick, r in zip(ax.get_yticklabels(), ordered):
            if r["name"] == ag_name:
                tick.set_fontweight("bold")
                tick.set_color(AGENT_COLORS[ag_name])

        our_row = next(r for r in ranking if r["name"] == ag_name)
        ax.set_title(
            f"{ag_name}\nPuesto #{our_row['overall_rank']}/16 (Rank {our_row['mean_rank']:.1f}, #1: {our_row['win_rate_pct']:.0f}%) | "
            f"{our_row['mean_score']:.3f} ± {our_row['std_score']:.3f}",
            fontsize=8.8,
            fontweight="bold",
            color=AGENT_COLORS[ag_name],
        )
        ax.set_xlim(0.0, 3.18)
        ax.set_xlabel("Pts / Ronda (10 seeds)", fontsize=8.5)
        ax.grid(axis="x", alpha=0.3)

        for bar, r in zip(bars, ordered):
            if r["name"] == ag_name or r["overall_rank"] in (1, 2, 16) or r["name"] == "Tit For Tat":
                ax.text(
                    r["mean_score"] + r["std_score"] + 0.03,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{r['mean_score']:.3f}",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    fontweight="bold" if r["name"] == ag_name else "normal",
                )

    ax6 = axes[1, 2]
    box_names = [name for name, _ in agent_factories]
    box_data = [
        next(r for r in indiv_data[nm] if r["name"] == nm)["seed_scores"] for nm in box_names
    ]
    tft_scores = next(
        r for r in indiv_data["5. Mitcha (RL Olvido)"] if r["name"] == "Tit For Tat"
    )["seed_scores"]
    box_data.append(tft_scores)
    short_x = [
        "1. Cloud\n(g=0)",
        "2. Rulito\n(1-Step)",
        "3. Gary\n(Expect.)",
        "4. Base\n(CDDC)",
        "5. Mitcha\n(Olvido)",
        "Tit For\nTat",
    ]
    b_colors = [AGENT_COLORS[nm] for nm in box_names] + ["#f1c40f"]

    bp = ax6.boxplot(
        box_data,
        patch_artist=True,
        widths=0.50,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for patch, col in zip(bp["boxes"], b_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for i, sc_list in enumerate(box_data, 1):
        jitter = np.linspace(-0.12, 0.12, len(sc_list))
        ax6.scatter(np.full(len(sc_list), i) + jitter, sc_list, color="black", s=14, alpha=0.65, zorder=4)
        ax6.text(
            i,
            max(sc_list) + 0.025,
            f"{np.mean(sc_list):.3f}\n±{np.std(sc_list):.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )

    ax6.set_xticks(range(1, len(short_x) + 1))
    ax6.set_xticklabels(short_x, fontsize=8, fontweight="bold")
    ax6.set_ylim(1.80, 2.88)
    ax6.set_ylabel("Pts / Ronda en Axelrod 1980 (10 seeds)", fontsize=8.5)
    ax6.set_title(
        "6. Distribución sobre las 10 Semillas (Seeds 0..9)\nComparativa directa de estabilidad y puntaje",
        fontsize=9.5,
        fontweight="bold",
    )
    ax6.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_fig = output_dir / "fig_torneos_10seeds_5agentes.png"
    plt.savefig(out_fig, dpi=170)
    plt.close(fig)
    print(f"[OK] Figura guardada en {out_fig}")


def plot_harper_and_mega_tournament(
    harper_10seeds: list[dict],
    mega_ranking: list[dict],
    output_dir: Path,
) -> None:
    """Genera `fig_megatorneo_harper.png` comparando el benchmark de Harper y el Mega-Torneo."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 8.2))
    n_harper = len(harper_10seeds)
    n_mega = len(mega_ranking)
    fig.suptitle(
        f"Verificación en Ecosistemas Avanzados: Benchmark de Harper ({n_harper} Jugadores, 10 Seeds) y Mega-Torneo ({n_mega} Estrategias)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    our_names = set(AGENT_COLORS.keys())

    # Panel izquierdo: Harper et al. (2017)
    ax0 = axes[0]
    sel_h = [r for r in harper_10seeds if r["overall_rank"] <= 20 or r["name"] in our_names][::-1]
    y0 = np.arange(len(sel_h))
    m0 = [r["mean_score"] for r in sel_h]
    s0 = [r["std_score"] for r in sel_h]
    c0 = []
    for r in sel_h:
        if r["name"] in AGENT_COLORS:
            c0.append(AGENT_COLORS[r["name"]])
        elif any(k in r["name"] for k in ("Evolved", "PSO", "Winner", "DBS")):
            c0.append("#6A1B9A")
        elif "Tit For Tat" in r["name"] or "Shubik" in r["name"] or "Grudger" in r["name"]:
            c0.append("#f1c40f")
        else:
            c0.append("#7f8c8d")

    bars0 = ax0.barh(y0, m0, xerr=s0, color=c0, edgecolor="#2c3e50", height=0.72, alpha=0.92, capsize=2)
    ax0.set_yticks(y0)
    ax0.set_yticklabels([f"#{r['overall_rank']:2d}/{n_harper}  {r['name'][:30]}" for r in sel_h], fontsize=7.8)
    for tick, r in zip(ax0.get_yticklabels(), sel_h):
        if r["name"] in AGENT_COLORS:
            tick.set_fontweight("bold")
            tick.set_color(AGENT_COLORS[r["name"]])
    ax0.set_xlim(1.5, 3.25)
    ax0.set_xlabel("Puntaje Medio por Ronda (10 seeds)", fontsize=9)
    ax0.set_title(
        f"1. Benchmark Harper et al. (2017) — {n_harper} Estrategias\nTop 20 + Desempeño de Nuestras 5 Generaciones",
        fontsize=9.8,
        fontweight="bold",
    )
    ax0.grid(axis="x", alpha=0.3)
    for bar, r in zip(bars0, sel_h):
        ax0.text(
            r["mean_score"] + r["std_score"] + 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['mean_score']:.3f}",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if r["name"] in our_names else "normal",
        )

    # Panel derecho: Mega-Torneo
    ax1 = axes[1]
    sel_m = [r for r in mega_ranking if r["overall_rank"] <= 18 or r["name"] in our_names][::-1]
    y1 = np.arange(len(sel_m))
    m1 = [r["mean_score"] for r in sel_m]
    c1 = [
        AGENT_COLORS[r["name"]]
        if r["name"] in AGENT_COLORS
        else ("#6A1B9A" if any(k in r["name"] for k in ("Evolved", "PSO", "Winner", "DBS")) else "#7f8c8d")
        for r in sel_m
    ]
    bars1 = ax1.barh(y1, m1, color=c1, edgecolor="#2c3e50", height=0.72, alpha=0.92)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([f"#{r['overall_rank']:3d}/{n_mega}  {r['name'][:30]}" for r in sel_m], fontsize=7.8)
    for tick, r in zip(ax1.get_yticklabels(), sel_m):
        if r["name"] in AGENT_COLORS:
            tick.set_fontweight("bold")
            tick.set_color(AGENT_COLORS[r["name"]])
    ax1.set_xlim(1.5, 3.18)
    ax1.set_xlabel(f"Puntaje Medio por Ronda en el Mega-Torneo ({n_mega} Estrategias)", fontsize=9)
    ax1.set_title(
        f"2. Mega-Torneo General — {n_mega} Estrategias de Axelrod\nTop 18 + Posiciones de Nuestras 5 Generaciones",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.grid(axis="x", alpha=0.3)
    for bar, r in zip(bars1, sel_m):
        ax1.text(
            r["mean_score"] + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['mean_score']:.3f} (#{r['overall_rank']})",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if r["name"] in our_names else "normal",
        )

    legend_patches = [
        mpatches.Patch(color="#2e7d32", label="5. Mitcha (RL Olvido)"),
        mpatches.Patch(color="#7b3fa0", label="3. Gary (Expectimax H=2 + Markov)"),
        mpatches.Patch(color="#1565c0", label="4. Base MDP Fija (CDDC)"),
        mpatches.Patch(color="#ef6c00", label="2. Rulito (1-Step g=0.90)"),
        mpatches.Patch(color="#d62728", label="1. Cloud (Miope g=0)"),
        mpatches.Patch(color="#6A1B9A", label="Entrenados Harper et al. (RL/ANN/FSM/PSO)"),
        mpatches.Patch(color="#f1c40f", label="Clásicas Axelrod (TFT / Shubik / Grudger)"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=4,
        fontsize=8.0,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.005),
    )

    plt.tight_layout(rect=[0, 0.065, 1, 0.95])
    out_fig = output_dir / "fig_megatorneo_harper.png"
    plt.savefig(out_fig, dpi=170)
    plt.close(fig)
    print(f"[OK] Figura guardada en {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Torneos multi-semilla (Axelrod, Harper y Mega-Torneo).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "data",
        help="Directorio donde guardar tournaments_10seeds_and_harper.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "assets" / "figures",
        help="Directorio donde guardar las figuras comparativas",
    )
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print("1. Estimando tabla empírica base T_0 (173,130 transiciones)...")
    freq = collect_frequency_table(build_training_pool(), turns=200, repetitions=1, seed=42)
    p0 = freq.p_coop
    bellman_res = solve_bellman(p0, gamma=0.90)
    pi0 = bellman_res.policy

    agent_factories: list[tuple[str, Callable[[], axl.Player]]] = [
        ("1. Cloud (Miope g=0)", lambda: CloudMiope(exploration_turns=10)),
        ("2. Rulito (1-Step g=0.90)", lambda: RulitoBellman(gamma=0.90, exploration_turns=10)),
        ("3. Expectimax H=2 + Markov", lambda: ExpectimaxMarkovAgent(horizon=2, gamma=0.90)),
        (
            "4. Base MDP Fija (CDDC)",
            lambda: EmpiricalPolicyAgent(policy=pi0, player_name="4. Base MDP Fija (CDDC)"),
        ),
        (
            "5. Mitcha (RL Olvido)",
            lambda: ForgettingTransitionRLAgent(
                prior_p=p0,
                gamma=0.90,
                initial_count=2.0,
                forgetting_factor=0.90,
                player_name="5. Mitcha (RL Olvido)",
            ),
        ),
    ]

    axelrod_15_factories = [(lambda cls=s: cls()) for s in axl.axelrod_first_strategies]

    print("\n2. Evaluando Primer Torneo de Axelrod (1980) por agente (10 seeds = 0..9)...")
    individual_axelrod_10seeds: dict[str, list[dict]] = {}
    for ag_name, ag_factory in agent_factories:
        res = run_tournament_10_seeds([ag_factory] + axelrod_15_factories, turns=200, seeds=SEEDS_10)
        individual_axelrod_10seeds[ag_name] = res
        our_row = next(r for r in res if r["name"] == ag_name)
        print(
            f"   {ag_name:<30} -> Puesto #{our_row['overall_rank']:2d}/16 "
            f"(Rank medio: {our_row['mean_rank']:.2f}) | "
            f"{our_row['mean_score']:.3f} ± {our_row['std_score']:.3f} pts/ronda | "
            f"%#1: {our_row['win_rate_pct']:.0f}%"
        )

    print("\n3. Evaluando Benchmark de Harper et al. (2017) (10 seeds)...")
    harper_classes = [
        axl.EvolvedLookerUp2_2_2,
        axl.EvolvedANN5,
        axl.EvolvedFSM16,
        axl.PSOGambler2_2_2,
        axl.Winner12,
        axl.FoolMeOnce,
        axl.DBS,
        axl.ZDExtort2,
        axl.ZDGTFT2,
        axl.ZDSet2,
        axl.OmegaTFT,
        axl.OriginalGradual,
        axl.Gradual,
        axl.APavlov2006,
        axl.APavlov2011,
        axl.WinStayLoseShift,
        axl.MetaHunter,
        axl.CyclerDDC,
        axl.CyclerCCCD,
        axl.Bully,
        axl.Alternator,
        axl.TitForTat,
        axl.Grudger,
        axl.FirstByDavis,
        axl.FirstByJoss,
        axl.FirstByDowning,
        axl.FirstByShubik,
        axl.FirstByNydegger,
        axl.FirstByGrofman,
        axl.Defector,
        axl.Cooperator,
        axl.Random,
    ]
    harper_factories = [f for _, f in agent_factories] + [(lambda cls=s: cls()) for s in harper_classes]
    harper_10seeds = run_tournament_10_seeds(harper_factories, turns=200, seeds=SEEDS_10)
    harper_ours = {
        name: next(r for r in harper_10seeds if r["name"] == name) for name, _ in agent_factories
    }

    print("\n4. Evaluando Mega-Torneo sobre estrategias de tiempo corto de Axelrod...")
    seen_names: set[str] = set()
    mega_classes = []
    for cls in axl.short_run_time_strategies:
        try:
            nm = cls().name
            if any(bad in nm.lower() for bad in ["mind", "darwin", "human", "meta", "ann noise", "qlearner"]):
                continue
            if nm not in seen_names:
                seen_names.add(nm)
                mega_classes.append(cls)
            if len(mega_classes) >= 166:
                break
        except Exception:
            continue

    mega_players = [f() for _, f in agent_factories] + [cls() for cls in mega_classes]
    n_mega = len(mega_players)
    mega_res = axl.Tournament(mega_players, turns=200, repetitions=1, seed=42).play(progress_bar=False)

    mega_ranking = []
    for pos, p_idx in enumerate(mega_res.ranking, 1):
        p = mega_players[p_idx]
        norm_sc = [float(x) for x in mega_res.normalised_scores[p_idx]]
        mega_ranking.append(
            {
                "overall_rank": pos,
                "name": p.name,
                "mean_score": float(np.mean(norm_sc)),
                "std_score": float(np.std(norm_sc)),
            }
        )
    mega_ranking.sort(key=lambda x: x["mean_score"], reverse=True)
    for pos, item in enumerate(mega_ranking, 1):
        item["overall_rank"] = pos
    mega_ours = {
        name: next(r for r in mega_ranking if r["name"] == name) for name, _ in agent_factories
    }

    out_json = args.data_dir / "tournaments_10seeds_and_harper.json"
    all_data = {
        "seeds": SEEDS_10,
        "individual_axelrod_10seeds": individual_axelrod_10seeds,
        "harper_n_players": len(harper_factories),
        "harper_10seeds": harper_10seeds,
        "harper_ours": harper_ours,
        "mega_n_players": n_mega,
        "mega_tournament_171": mega_ranking,
        "mega_ours": mega_ours,
    }
    out_json.write_text(json.dumps(all_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resultados guardados en {out_json} ({time.time() - t_start:.1f}s total).")

    plot_axelrod_10seeds_per_agent(individual_axelrod_10seeds, agent_factories, args.output_dir)
    plot_harper_and_mega_tournament(harper_10seeds, mega_ranking, args.output_dir)


if __name__ == "__main__":
    main()
