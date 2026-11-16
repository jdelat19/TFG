#!/usr/bin/env python3
"""Compara la IA personalizada (LinUCB) con la tabla fija y con elegir al azar.

Simula muchas personas virtuales con gustos distintos (user_simulator.py),
a veces mal y a veces contentas, y para cada estrategia mide:
  - acierto: % de veces que elige la mejor acción para esa persona
  - mejora:  cuánto sube de media el ánimo (valencia) tras la acción
  - molesta: % de veces que, estando contenta, hace algo que le molesta

No necesita ROS. Imprime una tabla y guarda la gráfica en --out.

Uso:  ai_benchmark.py [--people 200] [--episodes 100] [--out ia_aprendizaje.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from emotions import BEHAVIORS
from personal_ai import ACTIONS, LinUCB, dominant, features, mood_alpha, valence
from user_simulator import POSITIVE, SimulatedPerson, run_policy


def fixed_table(rng):
    return (lambda probs: BEHAVIORS[dominant(probs)]), (lambda *args: None)


def random_policy(rng):
    return (lambda probs: ACTIONS[int(rng.integers(len(ACTIONS)))]), (lambda *args: None)


def linucb(alpha):
    def make(rng):
        model = LinUCB(alpha=alpha, rng=rng)
        return (lambda probs: model.select(features(probs),
                                           alpha=mood_alpha(alpha, valence(probs))),
                lambda probs, action, reward: model.update(features(probs), action, reward))
    return make


def evaluate(make_policy, people, episodes, seed=0):
    rewards, hits = np.zeros((people, episodes)), np.zeros((people, episodes))
    annoyed = np.full((people, episodes), np.nan)
    for i in range(people):
        rng = np.random.default_rng(seed + i)
        person = SimulatedPerson.random(f"p{i}", rng=rng)
        choose, update = make_policy(rng)
        log = []
        rewards[i], hits[i] = run_policy(person, choose, update, episodes, log=log)
        for k, (emotion, action, _) in enumerate(log):
            if emotion in POSITIVE:
                annoyed[i, k] = action in person.annoying_actions(emotion)
    return rewards.mean(axis=0), hits.mean(axis=0), np.nanmean(annoyed, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--people", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", default="ia_aprendizaje.png")
    args = parser.parse_args([a for a in sys.argv[1:] if ":=" not in a])

    policies = [("Tabla fija", fixed_table), ("Al azar", random_policy),
                ("LinUCB α=0.5", linucb(0.5)), ("LinUCB α=1.0", linucb(1.0))]
    results = {name: evaluate(make, args.people, args.episodes) for name, make in policies}

    n = args.episodes
    tenth = max(1, n // 6)
    print(f"{args.people} personas virtuales, {n} episodios cada una\n")
    print(f"{'Estrategia':14s} {'acierto inicio':>15s} {'acierto final':>14s} "
          f"{'mejora final':>13s} {'molesta final':>14s}")
    for name, (rewards, hits, annoyed) in results.items():
        print(f"{name:14s} {hits[:tenth].mean():14.0%} {hits[-tenth:].mean():14.0%} "
              f"{rewards[-tenth:].mean():+13.2f} {annoyed[-tenth:].mean():14.0%}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(1, n + 1)
    kernel = np.ones(5) / 5
    for name, (rewards, hits, annoyed) in results.items():
        ax1.plot(x[4:], np.convolve(hits, kernel, "valid") * 100, label=name)
        ax2.plot(x[4:], np.convolve(rewards, kernel, "valid"), label=name)
        ax3.plot(x[4:], np.convolve(annoyed, kernel, "valid") * 100, label=name)
    ax1.set(xlabel="Episodio", ylabel="Elige la mejor acción (%)", ylim=(0, 100),
            title="Acierto (media móvil de 5)")
    ax2.set(xlabel="Episodio", ylabel="Mejora del ánimo (valencia)",
            title="Recompensa (media móvil de 5)")
    ax3.set(xlabel="Episodio", ylabel="Hace algo que le molesta (%)", ylim=(0, 40),
            title="Contenta: le molesta (media móvil de 5)")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
    ax1.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nGráfica guardada en {args.out}")


if __name__ == "__main__":
    main()
