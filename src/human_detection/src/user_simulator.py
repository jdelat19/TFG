"""Personas virtuales para probar y medir la IA personalizada sin robot.

Cada persona tiene unos gustos ocultos: para cada emoción, cuánto le cambia
el ánimo (la valencia) cada acción del robot. Por ejemplo, a una persona
triste puede animarla que el robot juegue y a otra que la consuele; y estando
contenta a una puede molestarle que el robot la salude y a otra no. El
aprendizaje tiene que descubrirlo probando.

Lo que "ve" la IA imita a HSEmotion: probabilidades de las 7 emociones con
ruido alrededor de la emoción real de la persona.
"""
import numpy as np

from emotions import EMOTIONS
from personal_ai import ACTIONS, VALENCE

NEGATIVE = ("triste", "enojo", "disgusto", "miedo")
# Contenta: le gusta una acción, le molestan dos y el resto le da igual
POSITIVE = ("feliz",)
HAPPY_BASE = 0.6   # ánimo de partida contenta (una cara real casi nunca da 1.0)
LIKED = 0.3        # cuánto sube el ánimo la acción que le gusta
ANNOYED = -0.6     # cuánto baja el ánimo una acción que le molesta


class SimulatedPerson:
    """Persona con gustos ocultos.

    effects[emoción][acción] = cambio medio de valencia que le produce esa
    acción estando con esa emoción. `noise` es la variación de un día a otro.
    """

    def __init__(self, name, effects, noise=0.15, rng=None):
        self.name = name
        self.effects = effects
        self.noise = noise
        self.rng = rng or np.random.default_rng()

    @classmethod
    def random(cls, name, rng=None, noise=0.15):
        """Persona al azar:
        - con cada emoción negativa (y neutral, sorpresa) hay una acción que le
          ayuda mucho (+0.8), otra algo (+0.4), y el resto da igual o molesta;
        - contenta, una acción le gusta (LIKED), dos le molestan (ANNOYED) y el
          resto le da igual."""
        rng = rng or np.random.default_rng()
        effects = {}
        for e in EMOTIONS:
            if e in POSITIVE:
                row = {a: float(rng.uniform(-0.05, 0.05)) for a in ACTIONS}
                liked, *annoying = rng.choice(len(ACTIONS), size=3, replace=False)
                row[ACTIONS[liked]] = LIKED
                for i in annoying:
                    row[ACTIONS[i]] = ANNOYED
            else:
                row = {a: float(rng.uniform(-0.3, 0.1)) for a in ACTIONS}
                best, second = rng.choice(len(ACTIONS), size=2, replace=False)
                row[ACTIONS[best]] = 0.8
                row[ACTIONS[second]] = 0.4
            effects[e] = row
        return cls(name, effects, noise, rng)

    def best_action(self, emotion):
        row = self.effects[emotion]
        return max(row, key=row.get)

    def good_actions(self, emotion):
        """Acción acertada: la que más le ayuda (o la que le gusta, contenta)."""
        return {self.best_action(emotion)}

    def annoying_actions(self, emotion):
        return {a for a, v in self.effects[emotion].items() if v <= ANNOYED / 2}

    def observe(self, emotion, sharpness=6.0):
        """Probabilidades que daría el clasificador para esa emoción real."""
        alpha = np.ones(len(EMOTIONS))
        alpha[EMOTIONS.index(emotion)] = sharpness
        p = self.rng.dirichlet(alpha)
        return dict(zip(EMOTIONS, p.tolist()))

    def react(self, emotion, action):
        """Valencia antes y después de la acción del robot."""
        v0 = HAPPY_BASE if emotion in POSITIVE else VALENCE[emotion]
        change = self.effects[emotion][action] + self.rng.normal(0, self.noise)
        return v0, float(np.clip(v0 + change, -1.0, 1.0))

    def random_mood(self, happy=0.4):
        """Emoción al azar: contenta con probabilidad `happy`; si no, negativa."""
        if self.rng.random() < happy:
            return POSITIVE[int(self.rng.integers(len(POSITIVE)))]
        return NEGATIVE[int(self.rng.integers(len(NEGATIVE)))]


def mood_probabilities(emotion, v):
    """Probabilidades (sin ruido) que mostraría la cara de alguien con emoción de
    base `emotion` y ánimo actual `v`: se mezcla con "feliz" si ha mejorado y
    con "enojo" si ha empeorado. Contenta parte de feliz + neutral."""
    p = np.zeros(len(EMOTIONS))
    if emotion in POSITIVE:
        base = HAPPY_BASE   # = HAPPY_BASE * feliz + (1 - HAPPY_BASE) * neutral
        p[EMOTIONS.index("feliz")], p[EMOTIONS.index("neutral")] = base, 1.0 - base
    else:
        base = VALENCE[emotion]
        p[EMOTIONS.index(emotion)] = 1.0
    if v >= base:
        target, room = "feliz", 1.0 - base
    else:
        target, room = "enojo", base - VALENCE["enojo"]
    # Sin margen (p. ej. ya está enfadada y empeora) la cara no cambia más
    k = float(np.clip(abs(v - base) / room, 0.0, 1.0)) if room > 1e-6 else 0.0
    p = (1.0 - k) * p
    p[EMOTIONS.index(target)] += k
    return dict(zip(EMOTIONS, p.tolist()))


def run_policy(person, choose, update, episodes, happy=0.4, log=None):
    """Simula `episodes` episodios. choose(probs) -> acción; update(probs,
    acción, recompensa). Devuelve listas de recompensa y de si acertó
    (good_actions). Si se da `log`, le añade (emoción, acción, recompensa)."""
    rewards, hits = [], []
    for _ in range(episodes):
        emotion = person.random_mood(happy)
        probs = person.observe(emotion)
        action = choose(probs)
        v0, v1 = person.react(emotion, action)
        reward = v1 - v0
        update(probs, action, reward)
        rewards.append(reward)
        hits.append(action in person.good_actions(emotion))
        if log is not None:
            log.append((emotion, action, reward))
    return rewards, hits
