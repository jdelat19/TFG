#!/usr/bin/env python3
"""Pruebas de la IA personalizada (personal_ai.py) con personas virtuales."""
import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from emotions import BEHAVIORS, EMOTIONS
import personal_ai as ai
from user_simulator import NEGATIVE, SimulatedPerson, mood_probabilities, run_policy


def onehot(emotion):
    return {e: float(e == emotion) for e in EMOTIONS}


def test_valence_goes_from_sad_to_happy():
    assert ai.valence(onehot("feliz")) == 1.0
    assert ai.valence(onehot("enojo")) < ai.valence(onehot("triste")) < 0
    assert ai.valence({"Feliz": 0.5, "Triste": 0.5}) == pytest.approx(0.1)   # mayúsculas
    assert ai.valence({}) is None


def test_cold_start_follows_the_fixed_table():
    """Sin experiencia, LinUCB elige lo mismo que la tabla fija."""
    model = ai.LinUCB(rng=np.random.default_rng(0))
    for e in EMOTIONS:
        assert model.select(ai.features(onehot(e))) == BEHAVIORS[e], e


def test_learns_what_helps_each_person():
    """Con la persona mal, tras 150 episodios acierta mucho más que la tabla fija."""
    hits_ai, hits_table = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        person = SimulatedPerson.random("p", rng=rng)
        model = ai.LinUCB(rng=rng)
        _, hits = run_policy(person, lambda p: model.select(
                                 ai.features(p), alpha=ai.mood_alpha(model.alpha, ai.valence(p))),
                             lambda p, a, r: model.update(ai.features(p), a, r), 150, happy=0.0)
        hits_ai += hits[-10:]
        _, hits = run_policy(person, lambda p: BEHAVIORS[ai.dominant(p)], lambda *a: None, 10,
                             happy=0.0)
        hits_table += hits
    assert np.mean(hits_ai) > 0.55
    assert np.mean(hits_ai) > np.mean(hits_table) + 0.3


def test_each_person_has_its_own_model(tmp_path):
    """Lo que anima a una persona no cambia lo que sabe de otra."""
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path))
    x = ai.features(onehot("triste"))
    manager.profile("ana").model.update(x, "play", 1.0)
    assert manager.profile("ana").model.best(x) == "play"
    assert manager.profile("luis").model.best(x) == BEHAVIORS["triste"]


def test_profile_round_trip(tmp_path):
    profile = ai.Profile("Ana")
    x = ai.features(onehot("miedo"))
    for _ in range(3):
        profile.model.update(x, "sniff", 0.9)
    profile.history.append({"emotion": "miedo", "action": "sniff", "reward": 0.9})
    profile.save(str(tmp_path))
    loaded = ai.Profile.load("Ana", str(tmp_path))
    assert loaded.model.best(x) == "sniff"
    assert loaded.model.counts["sniff"] == 3 and len(loaded.history) == 1
    assert ai.list_profiles(str(tmp_path)) == ["Ana"]


def feed(manager, t0, t1, person, emotion_probs, dt=0.1):
    t = t0
    while t < t1:
        manager.add_sample(t, person, emotion_probs(t))
        t += dt


def test_episode_rewards_the_action_that_improved_the_mood(tmp_path):
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2, measure=3, cooldown=1,
                                durations={a: 10 for a in ai.ACTIONS})
    feed(manager, 0, 2.5, "ana", lambda t: onehot("triste"))
    action, info = manager.step(2.5)
    assert info["phase"] == "act" and action == BEHAVIORS["triste"]
    # Durante la acción se va poniendo contenta
    feed(manager, 2.5, 12.6, "ana", lambda t: onehot("feliz") if t > 6 else onehot("triste"))
    manager.step(12.6)
    ep = manager.last_episode
    assert ep["learned"] and ep["reward"] == pytest.approx(1.8, abs=0.01)
    assert manager.profile("ana").history[-1]["action"] == action
    assert ai.Profile.load("ana", str(tmp_path)).model.counts[action] == 1


def test_episode_is_discarded_without_face(tmp_path):
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2,
                                durations={a: 10 for a in ai.ACTIONS})
    feed(manager, 0, 2.5, "ana", lambda t: onehot("enojo"))
    manager.step(2.5)
    feed(manager, 2.5, 12.6, None, lambda t: None)     # se va de delante de la cámara
    manager.step(12.6)
    assert not manager.last_episode["learned"]
    assert manager.profile("ana").history == []


def test_also_learns_when_the_person_is_fine(tmp_path):
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2)
    feed(manager, 0, 3, "ana", lambda t: onehot("feliz"))
    action, info = manager.step(3)
    assert info["phase"] == "act" and action == BEHAVIORS["feliz"]   # empieza por saludar


def test_trigger_limits_learning_to_low_mood(tmp_path):
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2, trigger=0.3)
    feed(manager, 0, 3, "ana", lambda t: onehot("feliz"))
    action, info = manager.step(3)
    assert info["phase"] == "wait" and action == BEHAVIORS["feliz"]


def test_explores_less_the_better_the_person_is():
    assert ai.mood_alpha(1.0, -1.0) == 1.0
    assert ai.mood_alpha(1.0, 0.0) == 0.5
    assert ai.mood_alpha(1.0, 1.0) == pytest.approx(0.15)


def happy_person(greet_effect, seed=0):
    """Persona a la que, contenta, saludar le produce greet_effect."""
    person = SimulatedPerson.random("p", rng=np.random.default_rng(seed))
    row = {a: 0.0 for a in ai.ACTIONS}
    row["greet"] = greet_effect
    if greet_effect < 0:
        row["idle"] = 0.3              # lo que sí le gusta
    person.effects["feliz"] = row
    return person


def greets_at_the_end(person, episodes=60):
    model = ai.LinUCB(rng=np.random.default_rng(1))
    log = []
    run_policy(person, lambda p: model.select(ai.features(p),
                                              alpha=ai.mood_alpha(model.alpha, ai.valence(p))),
               lambda p, a, r: model.update(ai.features(p), a, r), episodes, happy=1.0, log=log)
    return np.mean([a == "greet" for _, a, _ in log[-15:]])


def test_corrects_what_annoys_a_happy_person():
    """Si a una persona contenta le molesta que la salude, deja de hacerlo."""
    assert greets_at_the_end(happy_person(-0.6)) == 0.0


def test_keeps_what_a_happy_person_likes():
    """Si a una persona contenta le gusta que la salude, lo mantiene."""
    assert greets_at_the_end(happy_person(+0.3)) >= 0.8


def test_without_exploration_uses_the_best_known_action(tmp_path):
    profile = ai.Profile("ana")
    for _ in range(5):
        profile.model.update(ai.features(onehot("triste")), "sniff", 1.0)
    profile.save(str(tmp_path))
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2, explore=False, save=False)
    feed(manager, 0, 2.5, "ana", lambda t: onehot("triste"))
    assert manager.step(2.5)[0] == "sniff"


def test_simulated_person_best_action_helps_the_most():
    person = SimulatedPerson.random("p", rng=np.random.default_rng(3), noise=0.0)
    for e in NEGATIVE:
        best = person.best_action(e)
        gains = {a: person.react(e, a)[1] - person.react(e, a)[0] for a in ai.ACTIONS}
        assert max(gains, key=gains.get) == best


@pytest.mark.parametrize("emotion", list(EMOTIONS))
def test_virtual_face_matches_the_mood(emotion):
    """La cara de la persona virtual refleja su ánimo, incluso en los extremos
    (enfadada que empeora, contenta que mejora) sin dividir por cero."""
    for v in (-1.0, -0.9, -0.5, 0.0, 0.6, 1.0):
        probs = mood_probabilities(emotion, v)
        assert sum(probs.values()) == pytest.approx(1.0)
    if emotion != "enojo":
        assert ai.valence(mood_probabilities(emotion, -0.9)) < ai.valence(mood_probabilities(emotion, 0.9))


def test_angry_prefers_hiding_more_than_other_emotions():
    # Sin experiencia, con enojo esconderse gana con margen (sesgo fijo), y el
    # sesgo no se mete en lo aprendido (learned_table)
    model = ai.LinUCB(rng=np.random.default_rng(0))
    counts = {"enojo": 0, "disgusto": 0}
    for _ in range(200):
        for e in counts:
            x = ai.features(onehot(e))
            counts[e] += model.select(x, alpha=1.0) == "hide"
    assert counts["enojo"] == 200
    scores = model.scores(ai.features(onehot("enojo")))
    margin = scores["hide"][2] + model.bias("hide", ai.features(onehot("enojo"))) \
        - max(s[2] for a, s in scores.items() if a != "hide")
    assert margin >= ai.ANGRY_HIDE_BIAS - 1e-9
    table, _ = ai.Profile("x", model).learned_table()
    assert abs(table["enojo"]["hide"] - model.prior) < 1e-6


def test_angry_bias_gives_way_when_hiding_annoys():
    # Si esconderse le sienta mal cada vez, deja de elegirlo aunque esté enojado
    model = ai.LinUCB(rng=np.random.default_rng(0))
    x = ai.features(onehot("enojo"))
    for _ in range(15):
        model.update(x, "hide", -0.5)
    assert model.best(x) != "hide"


def test_waits_still_while_observing(tmp_path):
    # Mientras observa no arranca la acción de la tabla fija (luego cambiaría)
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2)
    feed(manager, 0, 1.5, "ana", lambda t: onehot("enojo"))
    action, info = manager.step(1.5)
    assert info["phase"] == "wait" and action == "idle"
    assert manager.step(1.5)[0] == "idle"


def test_hiding_lasts_until_the_robot_is_under_the_table(tmp_path):
    manager = ai.EpisodeManager(profiles_dir=str(tmp_path), observe=2, measure=3, settle=10)
    feed(manager, 0, 2.5, "ana", lambda t: onehot("enojo"))
    action, _ = manager.step(2.5)
    assert action == "hide"
    # A los 50 s todavía va hacia la mesa: no se corta
    feed(manager, 2.5, 55, "ana", lambda t: onehot("enojo"))
    manager.robot_phase(55, "hide", "enter")
    assert manager.step(55) == ("hide", manager.step(55)[1])
    # Ya escondido: acaba `settle` s después
    manager.robot_phase(60, "hide", "hidden")
    feed(manager, 55, 70.1, "ana", lambda t: onehot("neutral"))
    assert manager.step(69)[0] == "hide"
    manager.step(70.1)
    ep = manager.last_episode
    assert ep["action"] == "hide" and ep["learned"] and ep["reward"] > 0
