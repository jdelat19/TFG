#!/usr/bin/env python3
"""Persona virtual: sustituye a la cámara para probar la IA personalizada.

Tiene unos gustos ocultos (user_simulator.SimulatedPerson): con cada emoción
negativa hay una acción del robot que la anima mucho, otra algo y el resto da
igual o molesta; y contenta, una acción le gusta y dos le molestan (su cara
pasa a mostrar enfado). Publica en /human_state lo que publicaría la cámara
(probabilidades de las 7 emociones con ruido y "person") y su ánimo va
cambiando según el comportamiento que hace el robot.

Cada `mood_period` s, con el robot quieto, cambia de humor al azar (contenta
el 40% de las veces), para que la IA tenga ocasiones de aprender.

Entradas:  /turtlebot_emotion/state (String JSON): comportamiento del robot
Salidas:   /human_state (String JSON)

Parámetros:
  ~name         nombre con el que la ve la IA ("persona_virtual")
  ~seed         semilla de sus gustos (cambiarla = otra persona)
  ~effect_time  segundos que tarda una acción en hacer todo su efecto (8)
  ~mood_period  segundos entre cambios de humor (45)
"""
import json
import os
import sys

import numpy as np
import rospy
from std_msgs.msg import String

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from emotions import EMOTIONS
from personal_ai import ACTION_NAMES, VALENCE
from user_simulator import HAPPY_BASE, NEGATIVE, POSITIVE, SimulatedPerson, mood_probabilities


class VirtualPersonNode:
    def __init__(self):
        rospy.init_node("virtual_person")
        self.name = rospy.get_param("~name", "persona_virtual")
        self.effect_time = rospy.get_param("~effect_time", 8.0)
        self.mood_period = rospy.get_param("~mood_period", 45.0)
        self.rng = np.random.default_rng(rospy.get_param("~seed", 1))
        self.person = SimulatedPerson.random(self.name, rng=self.rng)
        self.pub = rospy.Publisher("/human_state", String, queue_size=10)
        rospy.Subscriber("/turtlebot_emotion/state", String, self.robot_callback, queue_size=1)

        self.behavior, self.behavior_since = None, rospy.get_time()
        self.new_mood(rospy.get_time())
        rospy.loginfo(f"Persona virtual '{self.name}'. Lo que le ayuda (oculto para la IA):")
        for e in NEGATIVE + POSITIVE:
            best = self.person.best_action(e)
            rospy.loginfo(f"  {e:9s} -> {ACTION_NAMES[best]} ({self.person.effects[e][best]:+.1f})")
        for e in POSITIVE:
            annoying = ", ".join(ACTION_NAMES[a] for a in sorted(self.person.annoying_actions(e)))
            rospy.loginfo(f"  {e:9s} le molesta: {annoying}")

    def new_mood(self, now):
        self.emotion = self.person.random_mood()
        self.v = self.base()
        self.mood_since = now
        rospy.loginfo(f"[persona virtual] ahora está {self.emotion}")

    def robot_callback(self, msg):
        try:
            behavior = json.loads(msg.data).get("behavior")
        except ValueError:
            return
        if behavior != self.behavior:
            self.behavior, self.behavior_since = behavior, rospy.get_time()
            self.v_start = self.v

    def base(self):
        return HAPPY_BASE if self.emotion in POSITIVE else VALENCE[self.emotion]

    def probabilities(self):
        """Probabilidades que daría HSEmotion para el ánimo actual, con ruido."""
        p = np.array(list(mood_probabilities(self.emotion, self.v).values()))
        p = 0.85 * p + 0.15 * self.rng.dirichlet(np.ones(len(EMOTIONS)))
        return dict(zip(EMOTIONS, p.tolist()))

    def step(self):
        now = rospy.get_time()
        if self.behavior in self.person.effects[self.emotion]:
            # La acción hace efecto poco a poco, con algo de ruido
            effect = self.person.effects[self.emotion][self.behavior]
            k = min(1.0, (now - self.behavior_since) / self.effect_time)
            target = getattr(self, "v_start", self.v) + effect * k
            self.v = float(np.clip(target + self.rng.normal(0, 0.03), -1.0, 1.0))
        # Cambia de humor solo con el robot quieto (entre episodios de la IA),
        # para no estropear la medida de un episodio a medias
        if now - self.mood_since > self.mood_period and self.behavior in (None, "idle"):
            self.new_mood(now)
            self.v_start = self.v
        probs = self.probabilities()
        self.pub.publish(String(data=json.dumps({
            "emotion": max(probs, key=probs.get).capitalize(),
            "confidence": max(probs.values()),
            "probabilities": probs,
            "person": self.name,
            "gesture": "Ninguno",
        })))

    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            self.step()
            rate.sleep()


if __name__ == "__main__":
    try:
        VirtualPersonNode().run()
    except rospy.ROSInterruptException:
        pass
