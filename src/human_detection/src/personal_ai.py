"""IA personalizada: el robot aprende qué acción mejora el ánimo de cada persona.

Es un problema de aprendizaje por refuerzo de un solo paso (bandido
contextual): en cada episodio el robot ve el estado de ánimo de la persona,
elige una acción, espera y mide cuánto ha mejorado su ánimo. Esa mejora es la
recompensa con la que aprende. Cada persona tiene su propio modelo: lo que
anima a una no tiene por qué animar a otra.

  Estado x   vector con las probabilidades de las 7 emociones (de HSEmotion)
             más un 1 (término independiente)
  Acción a   uno de los comportamientos de perro del TurtleBot (ACTIONS)
  Recompensa r = valencia media al final del episodio - valencia al empezar

Algoritmo: LinUCB (Li et al., 2010, "A contextual-bandit approach to
personalized news article recommendation"). Para cada acción mantiene un
modelo lineal de la recompensa, r ~ theta_a . x, con
    A_a = lambda*I + sum x x^T      b_a = lambda*theta0_a + sum r x
    theta_a = A_a^-1 b_a
y elige la acción con mayor
    theta_a . x  +  alpha * sqrt(x^T A_a^-1 x)
         ^ lo que espera ganar     ^ cuánto le falta por saber de ella
El segundo término hace que pruebe acciones poco conocidas (exploración) y se
reduce a medida que las prueba.

Aprende en cualquier estado de ánimo, para corregir también lo que molesta a
una persona cuando está contenta. Pero explorar es arriesgado: cuanto mejor
está la persona, menos explora (mood_alpha). Si está mal, prueba cosas nuevas;
si está bien, mantiene lo que funciona y solo cambia si su ánimo baja.

Arranque en frío: theta0_a da a cada acción una recompensa esperada inicial
`prior` en las emociones a las que respondía la tabla fija (BEHAVIORS), así
que al principio se comporta como antes y se va separando según aprende.

Este módulo no depende de ROS, así que se prueba con pytest.
"""
import json
import math
import os
import re
import time
from collections import deque

import numpy as np

from emotions import BEHAVIORS, EMOTIONS

# Acciones que puede elegir: los comportamientos de perro (dog_behaviors.py)
ACTIONS = ("greet", "console", "hide", "beside", "curious", "follow", "play", "sniff", "idle")
ACTION_NAMES = {
    "greet": "saludar", "console": "consolar", "hide": "esconderse",
    "beside": "ponerse al lado", "curious": "curiosear", "follow": "seguir",
    "play": "jugar", "sniff": "husmear", "idle": "sentarse",
}

# Valencia de cada emoción: cuánto de "bien" está la persona (-1 a 1)
VALENCE = {
    "feliz": 1.0, "sorpresa": 0.3, "neutral": 0.0, "disgusto": -0.6,
    "miedo": -0.7, "triste": -0.8, "enojo": -0.9,
}

# Preferencia fija al elegir: con enojo, esconderse (rabo entre las patas) gana
# `ANGRY_HIDE_BIAS` puntos por cada unidad de probabilidad de enojo. Se suma a la
# puntuación al elegir, no a lo aprendido: si a alguien le molesta de verdad
# que se esconda, las recompensas negativas acaban pesando más que el sesgo.
ANGRY_HIDE_BIAS = 0.25
CHOICE_BIAS = {"hide": {"enojo": ANGRY_HIDE_BIAS}}

PROFILES_DIR = os.path.expanduser("~/.tfg_ia/perfiles")
GUEST = "invitado"   # perfil de las personas no registradas


def normalize_probs(probs):
    """{emoción: probabilidad} con las claves en minúsculas, solo las 7
    emociones y sumando 1. None si no hay ninguna."""
    if not probs:
        return None
    p = {e: 0.0 for e in EMOTIONS}
    for k, v in probs.items():
        k = str(k).strip().lower()
        if k in p:
            p[k] += max(0.0, float(v))
    total = sum(p.values())
    if total <= 0:
        return None
    return {e: v / total for e, v in p.items()}


def valence(probs):
    """Ánimo de -1 (muy mal) a 1 (muy bien): media de VALENCE ponderada por
    las probabilidades."""
    p = normalize_probs(probs)
    if p is None:
        return None
    return sum(VALENCE[e] * p[e] for e in EMOTIONS)


def features(probs):
    """Vector de estado x: probabilidades de las 7 emociones y un 1."""
    p = normalize_probs(probs)
    return np.array([p[e] for e in EMOTIONS] + [1.0])


def dominant(probs):
    p = normalize_probs(probs)
    return max(p, key=p.get) if p else None


def mood_alpha(alpha, v0, floor=0.15):
    """Exploración según el ánimo: alpha entero con la persona muy mal (v0=-1),
    la mitad en neutral y solo `floor`*alpha con la persona muy bien (v0=1)."""
    return alpha * max(floor, min(1.0, (1.0 - v0) / 2.0))


def safe_name(name):
    """Nombre de fichero seguro para una persona."""
    name = re.sub(r"[^\w\- ]", "", str(name), flags=re.UNICODE).strip()
    return name or GUEST


class LinUCB:
    """Bandido contextual LinUCB con un modelo lineal por acción.

    `prior`: recompensa esperada inicial de la acción de la tabla fija para
    cada emoción (arranque en frío). `lam`: peso de esa opinión inicial, en
    "observaciones equivalentes". `alpha`: cuánto explora.
    """

    def __init__(self, actions=ACTIONS, alpha=0.5, lam=1.0, prior=0.3, rng=None):
        self.actions = tuple(actions)
        self.alpha, self.lam, self.prior = alpha, lam, prior
        self.d = len(EMOTIONS) + 1
        self.A = {a: lam * np.eye(self.d) for a in self.actions}
        self.b = {a: lam * self.prior_theta(a) for a in self.actions}
        self.counts = {a: 0 for a in self.actions}
        self.rng = rng or np.random.default_rng()

    def prior_theta(self, action):
        theta = np.zeros(self.d)
        for i, e in enumerate(EMOTIONS):
            if BEHAVIORS.get(e) == action:
                theta[i] = self.prior
        return theta

    def theta(self, action):
        return np.linalg.solve(self.A[action], self.b[action])

    def scores(self, x):
        """{acción: (recompensa esperada, incertidumbre, puntuación UCB)}."""
        out = {}
        for a in self.actions:
            A_inv_x = np.linalg.solve(self.A[a], x)
            mean = float(self.theta(a) @ x)
            width = float(math.sqrt(max(0.0, x @ A_inv_x)))
            out[a] = (mean, width, mean + self.alpha * width)
        return out

    @staticmethod
    def bias(action, x):
        """Preferencia fija de `action` en el estado x (CHOICE_BIAS)."""
        return sum(w * x[EMOTIONS.index(e)] for e, w in CHOICE_BIAS.get(action, {}).items())

    def select(self, x, allowed=None, alpha=None):
        """Acción con mayor UCB (empates al azar) entre las permitidas, más la
        preferencia fija (bias). `alpha` cambia la exploración solo para esta
        elección (ver mood_alpha)."""
        alpha = self.alpha if alpha is None else alpha
        scores = {a: m + alpha * w + self.bias(a, x) for a, (m, w, _) in self.scores(x).items()}
        candidates = [a for a in self.actions if allowed is None or a in allowed]
        best = max(scores[a] for a in candidates)
        ties = [a for a in candidates if scores[a] >= best - 1e-9]
        return ties[int(self.rng.integers(len(ties)))]

    def best(self, x):
        """Acción con mayor recompensa esperada (más la preferencia fija), sin exploración."""
        scores = self.scores(x)
        return max(self.actions, key=lambda a: scores[a][0] + self.bias(a, x))

    def update(self, x, action, reward):
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.counts[action] += 1

    def to_dict(self):
        return {"alpha": self.alpha, "lam": self.lam, "prior": self.prior,
                "actions": list(self.actions),
                "A": {a: self.A[a].tolist() for a in self.actions},
                "b": {a: self.b[a].tolist() for a in self.actions},
                "counts": self.counts}

    @classmethod
    def from_dict(cls, data, **overrides):
        params = {k: data[k] for k in ("alpha", "lam", "prior")}
        params.update(overrides)
        model = cls(actions=data["actions"], **params)
        for a in model.actions:
            if a in data["A"]:
                model.A[a] = np.array(data["A"][a])
                model.b[a] = np.array(data["b"][a])
                model.counts[a] = data["counts"].get(a, 0)
        return model


class Profile:
    """Modelo de una persona y su historial de episodios, guardado en JSON."""

    def __init__(self, name, model=None, history=None):
        self.name = name
        self.model = model or LinUCB()
        self.history = history or []

    @staticmethod
    def path(name, directory=PROFILES_DIR):
        return os.path.join(directory, safe_name(name) + ".json")

    @classmethod
    def load(cls, name, directory=PROFILES_DIR, **model_params):
        path = cls.path(name, directory)
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
            return cls(name, LinUCB.from_dict(data["model"], **model_params), data["history"])
        return cls(name, LinUCB(**model_params))

    def save(self, directory=PROFILES_DIR):
        os.makedirs(directory, exist_ok=True)
        path = self.path(self.name, directory)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"name": self.name, "model": self.model.to_dict(),
                       "history": self.history}, f)
        os.replace(tmp, path)   # así un corte a medias no deja el perfil roto

    def learned_table(self):
        """Para cada emoción (estado "puro"), recompensa esperada de cada acción
        y número de veces probada: lo que ha aprendido de esta persona."""
        table = {}
        for e in EMOTIONS:
            x = features({e: 1.0})
            scores = self.model.scores(x)
            table[e] = {a: round(scores[a][0], 3) for a in self.model.actions}
        tried = {}
        for ep in self.history:
            key = (ep["emotion"], ep["action"])
            tried[key] = tried.get(key, 0) + 1
        return table, tried


def list_profiles(directory=PROFILES_DIR):
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".json"))


class EpisodeManager:
    """Episodios de aprendizaje: estado -> acción -> esperar -> recompensa.

    Se le pasan muestras con add_sample(t, persona, probabilidades) y se le
    pregunta qué hacer con step(t), que devuelve la acción a ejecutar y, al
    cerrar un episodio, lo registra en el perfil de la persona.

    Fases:
      wait     observa a la persona `observe` s y empieza un episodio (con
               cualquier ánimo, salvo que esté por encima de `trigger`)
      act      ejecuta la acción elegida durante duration(acción) s. Esconderse
               dura lo que tarde el robot en llegar debajo de la mesa: acaba
               `settle` s después de que el robot diga que está escondido
               (robot_phase) y como mucho duration("hide")
      cooldown deja `cooldown` s de margen antes del siguiente episodio

    Mientras observa (wait) devuelve "idle": así el robot no empieza la acción
    de la tabla fija para cambiarla 2 s después por la que elige la IA.

    Un episodio se descarta (no se aprende de él) si cambia la persona o si no
    se le ve la cara en al menos `min_face` de las muestras.

    Con explore=False usa siempre la mejor acción conocida y no aprende
    (para enseñar lo aprendido sin que siga probando).
    """

    # hide es el máximo: buscar la mesa, ir, alinearse y entrar tarda ~1 min
    DEFAULT_DURATIONS = {"greet": 15.0, "console": 15.0, "hide": 120.0, "beside": 15.0,
                         "curious": 18.0, "follow": 15.0, "play": 12.0, "sniff": 20.0,
                         "idle": 12.0}

    def __init__(self, profiles_dir=PROFILES_DIR, observe=2.0, measure=5.0, trigger=None,
                 cooldown=4.0, min_face=0.6, durations=None, model_params=None,
                 save=True, explore=True, settle=10.0):
        self.profiles_dir = profiles_dir
        self.observe, self.measure, self.trigger = observe, measure, trigger
        self.cooldown, self.min_face, self.settle = cooldown, min_face, settle
        self.durations = dict(self.DEFAULT_DURATIONS, **(durations or {}))
        self.model_params = model_params or {}
        self.save_profiles = save
        self.explore = explore
        self.profiles = {}
        self.samples = deque()      # (t, persona, probs o None)
        self.phase, self.phase_start = "wait", 0.0
        self.episode = None
        self.last_episode = None

    # --- entrada ------------------------------------------------------------
    def add_sample(self, t, person, probs):
        """Una observación: persona (None si no se ve a nadie) y probabilidades
        de emoción (None si no hay cara)."""
        self.samples.append((t, person, normalize_probs(probs)))
        while self.samples and self.samples[0][0] < t - 60.0:
            self.samples.popleft()

    def profile(self, person):
        name = person or GUEST
        if name not in self.profiles:
            self.profiles[name] = Profile.load(name, self.profiles_dir, **self.model_params)
        return self.profiles[name]

    # --- utilidades ---------------------------------------------------------
    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s[0] <= t1]

    @staticmethod
    def mean_probs(samples):
        faces = [p for _, _, p in samples if p]
        if not faces:
            return None
        return {e: sum(p[e] for p in faces) / len(faces) for e in EMOTIONS}

    @staticmethod
    def current_person(samples):
        names = [n for _, n, p in samples if p and n]
        return max(set(names), key=names.count) if names else None

    def duration(self, action):
        return self.durations.get(action, 12.0)

    # --- ciclo ----------------------------------------------------------------
    def step(self, t):
        """Devuelve (acción, info). acción es None si no hay a nadie delante."""
        recent = self.window(t - self.observe, t)
        probs = self.mean_probs(recent)
        info = {"phase": self.phase, "valence": valence(probs) if probs else None,
                "emotion": dominant(probs) if probs else None,
                "person": self.current_person(recent)}

        if self.phase == "act":
            ep = self.episode
            info.update(person=ep["person"], action=ep["action"])
            if t < ep["t_end"]:
                return ep["action"], info
            self.finish_episode(t)
            self.phase, self.phase_start = "cooldown", t
            info["phase"] = "cooldown"

        if self.phase == "cooldown":
            if t - self.phase_start < self.cooldown:
                return "idle", info
            self.phase, self.phase_start = "wait", t
            info["phase"] = "wait"

        # wait: quieto mientras observa (sin nadie delante, None)
        if probs is None or len(recent) < 3 or t - self.phase_start < self.observe:
            return ("idle" if probs else None), info
        v0 = valence(probs)
        if self.trigger is not None and v0 >= self.trigger:
            # Solo se aprende con ánimo bajo: con el alto, la tabla fija
            return BEHAVIORS[dominant(probs)], info
        person = info["person"] or GUEST
        x = features(probs)
        model = self.profile(person).model
        if self.explore:
            action = model.select(x, alpha=mood_alpha(model.alpha, v0))
        else:
            action = model.best(x)
        self.episode = {"t0": t, "t_end": t + self.duration(action), "person": person, "x": x, "probs": probs, "v0": v0,
                        "emotion": dominant(probs), "action": action}
        self.phase, self.phase_start = "act", t
        info.update(phase="act", action=action, person=person)
        return action, info

    def robot_phase(self, t, behavior, phase):
        """Estado del robot (/turtlebot_emotion/state). Cuando está escondido
        (o se ha rendido sin mesa, que también acaba en "hidden"), el episodio
        de esconderse termina `settle` s después, para medir el ánimo ya debajo."""
        ep = self.episode
        if (self.phase == "act" and ep is not None and ep["action"] == behavior == "hide"
                and phase == "hidden" and not ep.get("settling")):
            ep["settling"] = True
            ep["t_end"] = min(ep["t_end"], t + self.settle)

    def finish_episode(self, t):
        """Calcula la recompensa del episodio y actualiza el modelo de la persona."""
        ep, self.episode = self.episode, None
        during = self.window(ep["t0"], t)
        faces = [s for s in during if s[2] is not None]
        result = dict(ep, t1=t, learned=False)
        for key in ("x", "t_end", "settling"):
            result.pop(key, None)
        if not during or len(faces) < self.min_face * len(during):
            result["reason"] = "no se le ha visto la cara lo suficiente"
        elif any(n not in (None, ep["person"]) and ep["person"] != GUEST for _, n, _ in faces):
            result["reason"] = "ha cambiado la persona"
        else:
            end = self.mean_probs(self.window(t - self.measure, t))
            if end is None:
                result["reason"] = "no se le ve al final"
            elif not self.explore:
                result["reason"] = "modo sin aprender"
                result["v1"] = valence(end)
            else:
                v1 = valence(end)
                reward = v1 - ep["v0"]
                profile = self.profile(ep["person"])
                profile.model.update(ep["x"], ep["action"], reward)
                profile.history.append({
                    "t": round(time.time()), "emotion": ep["emotion"], "action": ep["action"],
                    "v0": round(ep["v0"], 3), "v1": round(v1, 3), "reward": round(reward, 3)})
                if self.save_profiles:
                    profile.save(self.profiles_dir)
                result.update(v1=v1, reward=reward, learned=True)
        result["probs"] = {e: round(p, 3) for e, p in ep["probs"].items()}
        self.last_episode = result
        return result
