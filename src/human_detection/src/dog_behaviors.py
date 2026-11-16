"""Comportamientos de perro del TurtleBot2: su "lenguaje corporal".

Con una base que solo avanza y gira, el robot imita cómo reacciona un perro a
las emociones de su dueño. Es un mixin sobre TurtlebotBehaviors (usa sus
utilidades: track_person, drive_to, with_detour, turn_rate, behave_hide...).

  Comportamiento  Como un perro                       Tabla fija (emotions.BEHAVIORS)
  greet           saluda: viene rápido y mueve la cola feliz
  console         consuela: se acerca despacio y se    triste
                  queda muy cerca, quieto
  hide            rabo entre las patas: retrocede      enojo, disgusto
                  mirándote y se esconde bajo una mesa
  beside          se pone a tu lado                    miedo
  curious         ladea la cabeza y se acerca a        sorpresa
                  olisquear (avanza, para, avanza...)
  follow          te sigue a ~1 m                      neutral
  play            jugar: se contonea a los lados       (solo la IA)
  sniff           husmea por la zona sin alejarse      (solo la IA)
  idle            sentado mirándote                    (solo la IA)

Todos los giros se miden con la odometría (como behave_spin) y los avances
pasan por with_detour y por el safety_filter del nodo.

Respaldo en estudios sobre perros (detalle y referencias en
docs/perro_referencias.md):
  greet    se acercan a caras contentas y mueven la cola hacia el dueño
           (Müller et al. 2015; Albuquerque et al. 2021; Quaranta et al. 2007)
  console  se acercan, con actitud sumisa, a quien llora (Custance y Mayer 2012)
  hide     apartan la mirada y evitan a quien está enfadado
           (Somppi et al. 2016; Müller et al. 2015)
  beside   parcial: ante una amenaza buscan al dueño como refugio
           (Topál et al. 1998; Gácsi et al. 2013; Merola et al. 2012)
  curious, follow, play, sniff, idle: decisiones de diseño
"""
import math

import numpy as np
import rospy

import scan_utils as su
from turtlebot_behaviors import TurtlebotBehaviors, clip, make_twist


class DogBehaviors(TurtlebotBehaviors):
    """Mixin con los comportamientos de perro; ver la descripción del módulo."""

    # Mover la cola: giritos rápidos de ±15º alrededor del rumbo
    WAG_STEPS = (0.26, -0.26) * 4 + (0.0,)
    # Jugar: contoneo amplio de ±30º
    PLAY_STEPS = (0.5, -0.5) * 3 + (0.0,)
    # Ladear la cabeza (curiosidad): giro corto a un lado, pausa, al otro
    TILT_STEPS = (0.35, 0.0, -0.35, 0.0)

    def init_dog_params(self):
        self.console_distance = rospy.get_param("~console_distance", 0.5)
        self.follow_distance = rospy.get_param("~follow_distance", 1.0)
        self.beside_distance = rospy.get_param("~beside_distance", 0.6)
        self.curious_distance = rospy.get_param("~curious_distance", 0.7)
        self.sniff_radius = rospy.get_param("~sniff_radius", 1.5)
        self.backoff_distance = rospy.get_param("~backoff_distance", 0.35)

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def sway(self, key, steps, w_max, pause=0.0):
        """Gira por una secuencia de rumbos relativos al inicial (rad), parando
        `pause` s en cada uno. Devuelve (Twist, terminado)."""
        st, now, yaw = self.st, rospy.get_time(), self.pose[2]
        if key not in st:
            st[key] = {"yaw": yaw, "i": 0, "start": now, "reached": None}
        s = st[key]
        if s["i"] >= len(steps) or now - s["start"] > 3.0 * len(steps) + 5.0:
            return make_twist(), True
        target = su.normalize_angle(s["yaw"] + steps[s["i"]])
        diff = su.normalize_angle(target - yaw)
        w = self.turn_rate(abs(diff), w_max)
        if w == 0.0:
            if s["reached"] is None:
                s["reached"] = now
            if now - s["reached"] >= pause:
                s["i"], s["reached"] = s["i"] + 1, None
            return make_twist(), False
        return make_twist(0.0, math.copysign(w, diff)), False

    def arrived(self, cmd):
        """El acercamiento ha terminado (ni avanza ni casi gira) durante 1 s."""
        now = rospy.get_time()
        if cmd.linear.x != 0.0 or abs(cmd.angular.z) > 0.15:
            self.st["still_since"] = None
            return False
        if self.st.get("still_since") is None:
            self.st["still_since"] = now
        return now - self.st["still_since"] >= 1.0

    # ------------------------------------------------------------------
    # Comportamientos
    # ------------------------------------------------------------------
    def behave_greet(self):
        """Saluda: se acerca rápido y, al llegar, mueve la cola."""
        if self.st.get("dog") != "wag":
            cmd = self.behave_approach(self.approach_distance, self.max_v)
            if self.arrived(cmd):
                self.st["dog"] = "wag"
            return cmd
        cmd, done = self.sway("wag", self.WAG_STEPS, self.max_w)
        return self.behave_idle() if done else cmd

    def behave_console(self):
        """Consuela: se acerca despacio hasta quedarse muy cerca, quieto."""
        return self.behave_approach(self.console_distance, 0.5 * self.max_v)

    def behave_follow(self):
        """Te sigue: mantiene ~follow_distance (se acerca o se aparta)."""
        return self.behave_approach(self.follow_distance, 0.7 * self.max_v, keep_distance=True)

    def behave_play(self):
        """Jugar: se contonea a izquierda y derecha y vuelve a mirarte."""
        cmd, done = self.sway("play", self.PLAY_STEPS, self.max_w)
        return self.behave_idle() if done else cmd

    def beside_point(self):
        """Punto al lado de la persona (en odom). El ángulo se fija al empezar
        (a 70º de la línea persona-robot); si se recalculara con el robot ya
        moviéndose, el punto se iría desplazando y daría vueltas a su alrededor."""
        px, py = self.person
        if "beside_angle" not in self.st:
            rx, ry, _ = self.pose
            ax = math.atan2(ry - py, rx - px)       # de la persona hacia el robot
            self.st["beside_angle"] = ax + self.st["beside_side"] * math.radians(70)
        a = self.st["beside_angle"]
        return px + self.beside_distance * math.cos(a), py + self.beside_distance * math.sin(a)

    def behave_beside(self):
        """Se pone a tu lado (a ~70º de la línea persona-robot) y te mira."""
        self.track_person()
        if "beside_side" not in self.st:
            # El lado más despejado visto desde el robot
            left, right = self.free_space(math.pi / 3, 0.5), self.free_space(-math.pi / 3, 0.5)
            self.st["beside_side"] = 1.0 if left >= right else -1.0
        if not self.st.get("beside_done"):
            tx, ty = self.beside_point()
            cmd, reached = self.drive_to(tx, ty, tol=0.12, speed=0.7 * self.max_v)
            if not reached and rospy.get_time() - self.st.setdefault("beside_t", rospy.get_time()) < 20:
                return self.with_detour(cmd)
            self.st["beside_done"] = True
        return self.behave_idle()

    def behave_curious(self):
        """Curiosidad: ladea la cabeza y luego se acerca a olisquear a pasitos."""
        if not self.st.get("tilted"):
            cmd, done = self.sway("tilt", self.TILT_STEPS, 0.8, pause=0.6)
            if not done:
                return cmd
            self.st["tilted"] = True
        dist, ang = self.track_person()
        if dist <= self.curious_distance:
            return self.behave_idle()
        now = rospy.get_time()
        step = self.st.setdefault("sniff_step", {"from": self.pose[:2], "pause": None})
        if step["pause"] is not None:                      # olisqueando
            if now - step["pause"] < 1.2:
                return make_twist(0.0, clip(1.5 * ang, self.max_w))
            self.st["sniff_step"] = {"from": self.pose[:2], "pause": None}
            return make_twist()
        if math.hypot(self.pose[0] - step["from"][0], self.pose[1] - step["from"][1]) > 0.15:
            step["pause"] = now
            return make_twist()
        v = 0.08 if abs(ang) < 0.4 else 0.0
        return self.with_detour(make_twist(v, clip(1.5 * ang, self.max_w)))

    def behave_sniff(self):
        """Husmea: va a sitios cercanos al azar (sin alejarse de la persona),
        para y mueve el morro, y vuelta a empezar."""
        st, now = self.st, rospy.get_time()
        if "sniff_rng" not in st:
            st["sniff_rng"] = np.random.default_rng()
        goal = st.get("sniff_goal")
        if goal is None:
            # Elige el más despejado de 6 rumbos al azar, a 0.4 m
            rng = st["sniff_rng"]
            dirs = rng.uniform(-math.pi, math.pi, 6)
            best = max(dirs, key=lambda d: self.free_space(d))
            if self.free_space(best) < self.robot_radius + 0.5:
                return self.behave_idle()
            gx, gy = su.robot_to_odom(0.4 * math.cos(best), 0.4 * math.sin(best), self.pose)
            # Sin alejarse de la persona: si se va lejos, vuelve hacia ella
            px, py = self.person
            if math.hypot(gx - px, gy - py) > self.sniff_radius:
                gx, gy = px + (gx - px) * 0.6, py + (gy - py) * 0.6
            st["sniff_goal"] = goal = {"xy": (gx, gy), "t": now, "sniffing": None}
        if goal["sniffing"] is not None:
            cmd, done = self.sway("nose", (0.15, -0.15, 0.0), 0.6)
            if done or now - goal["sniffing"] > 4.0:
                st.pop("nose", None)
                st["sniff_goal"] = None
            return cmd
        cmd, reached = self.drive_to(*goal["xy"], tol=0.1, speed=0.08)
        if reached or now - goal["t"] > 10.0:
            goal["sniffing"] = now
            return make_twist()
        return self.with_detour(cmd)

    def behave_hide(self):
        """Rabo entre las patas: retrocede un poco mirando a la persona y luego
        busca una mesa donde esconderse (TurtlebotBehaviors.behave_hide)."""
        if "phase" not in self.st:
            self.set_phase("backoff")
            self.st["backoff_from"] = self.pose[:2]
        if self.st["phase"] == "backoff":
            moved = math.hypot(self.pose[0] - self.st["backoff_from"][0],
                               self.pose[1] - self.st["backoff_from"][1])
            elapsed = rospy.get_time() - self.st["phase_start"]
            if (moved < self.backoff_distance and elapsed < 6.0
                    and self.free_space(math.pi, 0.4) > self.robot_radius + 0.15):
                _, ang = self.track_person()
                return make_twist(-0.08, clip(1.5 * ang, 0.6))
            del self.st["phase"]          # empieza la búsqueda de mesa normal
        return super().behave_hide()
