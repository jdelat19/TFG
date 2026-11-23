#!/usr/bin/env python3
"""IA personalizada: elige qué hace el TurtleBot para mejorar el ánimo de cada persona.

Toda la lógica está en src/personal_ai.py (LinUCB y episodios); este nodo
solo la conecta con ROS.

Entradas:
  /human_state (String JSON) de human_detector_node.py: "probabilities" de las
               7 emociones y "person" (quién es, por la cara)
  /turtlebot_emotion/state (String JSON): comportamiento y fase del robot, para
               acabar "esconderse" cuando ya está debajo de la mesa

Salidas:
  /ai/action (String)       acción para turtlebot_emotion_node.py (~decision:=ia)
  /ai/state  (String JSON)  persona, ánimo, fase, puntuación de cada acción y
                            último episodio, para el menú y para depurar

Parámetros:
  ~alpha     exploración de LinUCB (1.0)
  ~prior     recompensa inicial de la acción de la tabla fija (0.3)
  ~trigger   si se da, solo aprende con el ánimo por debajo (por defecto, siempre)
  ~measure   segundos al final del episodio con los que se mide el ánimo (5)
  ~cooldown  segundos entre episodios (4)
  ~settle    segundos escondido antes de medir y acabar "esconderse" (10)
  ~durations {acción: segundos} para cambiar la duración de cada acción
  ~learn     false para usar lo aprendido sin seguir aprendiendo (no guarda)
"""
import json
import os
import sys

import rospy
from std_msgs.msg import String

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from face_id import UNKNOWN
from personal_ai import ACTION_NAMES, GUEST, EpisodeManager, features


class PersonalAINode:
    def __init__(self):
        rospy.init_node("personal_ai")
        learn = rospy.get_param("~learn", True)
        self.manager = EpisodeManager(
            trigger=rospy.get_param("~trigger", None),
            measure=rospy.get_param("~measure", 5.0),
            cooldown=rospy.get_param("~cooldown", 4.0),
            settle=rospy.get_param("~settle", 10.0),
            durations=rospy.get_param("~durations", {}),
            model_params={"alpha": rospy.get_param("~alpha", 1.0),
                          "prior": rospy.get_param("~prior", 0.3)},
            save=learn, explore=learn)
        self.action_pub = rospy.Publisher("/ai/action", String, queue_size=1)
        self.state_pub = rospy.Publisher("/ai/state", String, queue_size=1)
        self.reported = None
        rospy.Subscriber("/human_state", String, self.human_callback, queue_size=5)
        rospy.Subscriber("/turtlebot_emotion/state", String, self.robot_callback, queue_size=5)
        rospy.loginfo("IA personalizada lista")

    def human_callback(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        person = data.get("person")
        if person == UNKNOWN:
            person = GUEST
        self.manager.add_sample(rospy.get_time(), person, data.get("probabilities") or None)

    def robot_callback(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        self.manager.robot_phase(rospy.get_time(), data.get("behavior"), data.get("phase"))

    def step(self):
        now = rospy.get_time()
        action, info = self.manager.step(now)
        if action:
            self.action_pub.publish(String(data=action))

        ep = self.manager.last_episode
        if ep is not None and ep is not self.reported:
            self.reported = ep
            if ep["learned"]:
                rospy.loginfo(f"[IA] {ep['person']}: {ep['emotion']} + {ACTION_NAMES[ep['action']]}"
                              f" -> ánimo {ep['v0']:+.2f} -> {ep['v1']:+.2f}"
                              f" (recompensa {ep['reward']:+.2f})")
            else:
                rospy.loginfo(f"[IA] Episodio descartado: {ep['reason']}")

        person = info.get("person") or GUEST
        scores = {}
        probs = self.manager.mean_probs(self.manager.window(now - self.manager.observe, now))
        if probs:
            model = self.manager.profile(person).model
            scores = {a: [round(m, 3), round(w, 3), round(u, 3)]
                      for a, (m, w, u) in model.scores(features(probs)).items()}
        self.state_pub.publish(String(data=json.dumps({
            **{k: v for k, v in info.items() if k != "valence"},
            "valence": None if info["valence"] is None else round(info["valence"], 3),
            "action": action,
            "scores": scores,
            "episodes": len(self.manager.profile(person).history),
            "last_episode": {k: v for k, v in (ep or {}).items() if k != "probs"} or None,
        }, ensure_ascii=False)))

    def run(self):
        rate = rospy.Rate(2)
        while not rospy.is_shutdown():
            self.step()
            rate.sleep()


if __name__ == "__main__":
    try:
        PersonalAINode().run()
    except rospy.ROSInterruptException:
        pass
