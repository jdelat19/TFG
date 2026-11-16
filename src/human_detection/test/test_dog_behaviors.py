#!/usr/bin/env python3
"""Pruebas de los comportamientos de perro (dog_behaviors.py) sin ROS ni Gazebo.

Un simulador cinemático mínimo: en cada paso (10 Hz) se integra el Twist que
devuelve el comportamiento, se mueve el robot y se recalcula el /scan que vería
de la persona (un cilindro de 18 cm de radio) desde su nueva posición.
"""
import math
import os
import sys

import numpy as np
import pytest

rospy = pytest.importorskip("rospy")
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "scripts"))
import scan_utils as su
from dog_behaviors import DogBehaviors
from emotions import BEHAVIORS
from personal_ai import ACTIONS
from turtlebot_behaviors import make_twist

rospy.rostime.set_rostime_initialized(True)
DT = 0.1


class Clock:
    """Reloj falso para rospy.get_time(): avanza DT por paso de simulación."""
    t = 1000.0


@pytest.fixture(autouse=True)
def fake_time(monkeypatch):
    Clock.t = 1000.0
    monkeypatch.setattr(rospy, "get_time", lambda: Clock.t)


class Dog(DogBehaviors):
    def __init__(self, person=(1.5, 0.0), pose=(0.0, 0.0, 0.0)):
        self.max_v, self.max_w, self.rate_hz = 0.18, 1.2, 10.0
        self.robot_radius, self.safety_distance = 0.18, 0.35
        self.approach_distance, self.retreat_distance = 0.6, 1.5
        self.console_distance, self.follow_distance = 0.5, 1.0
        self.beside_distance, self.curious_distance = 0.6, 0.7
        self.sniff_radius, self.backoff_distance = 1.5, 0.35
        self.turn_slowdown, self.turn_min_angular = math.radians(25), 0.2
        self.turn_tolerance = math.radians(1)
        self.blind_front, self.bump_time = 0.0, -1e9
        self.st, self.pose = {}, pose
        self.world_person = person
        self.person, self.person_confirmed = person, False
        self.update_scan()

    def update_scan(self):
        """Puntos visibles del cilindro de la persona en el marco del robot."""
        cx, cy = self.world_person
        a = np.linspace(-math.pi, math.pi, 120, endpoint=False)
        wx, wy = cx + 0.18 * np.cos(a), cy + 0.18 * np.sin(a)
        rx, ry, _ = self.pose
        visible = (wx - cx) * (rx - cx) + (wy - cy) * (ry - cy) > 0
        xs, ys = su.odom_to_robot(wx[visible], wy[visible], self.pose)
        xs, ys = np.asarray(xs), np.asarray(ys)
        clusters = su.describe_clusters(xs, ys, su.cluster_points(xs, ys))
        self.scan = {"angles": np.arctan2(ys, xs), "ranges": np.hypot(xs, ys), "xs": xs,
                     "ys": ys, "clusters": clusters, "people": su.find_people(clusters),
                     "pose": self.pose}

    def run(self, method, steps):
        """Ejecuta el comportamiento `steps` ciclos; devuelve los Twist."""
        cmds = []
        for _ in range(steps):
            cmd = getattr(self, method)()
            cmds.append((cmd.linear.x, cmd.angular.z))
            x, y, yaw = self.pose
            yaw = su.normalize_angle(yaw + cmd.angular.z * DT)
            self.pose = (x + cmd.linear.x * DT * math.cos(yaw),
                         y + cmd.linear.x * DT * math.sin(yaw), yaw)
            Clock.t += DT
            self.update_scan()
        return np.array(cmds)

    def distance_to_person(self):
        return math.hypot(self.pose[0] - self.world_person[0], self.pose[1] - self.world_person[1])

    def facing_person(self):
        px, py = su.odom_to_robot(*self.world_person, self.pose)
        return abs(math.atan2(py, px))


def test_fixed_table_is_the_dog_one_and_all_actions_exist():
    assert BEHAVIORS["feliz"] == "greet" and BEHAVIORS["triste"] == "console"
    assert set(BEHAVIORS.values()) <= set(ACTIONS)
    node = pytest.importorskip("turtlebot_emotion_node")
    for action in ACTIONS:
        assert hasattr(DogBehaviors, node.TurtlebotEmotionNode.BEHAVIOR_METHODS[action]), action


def test_greet_comes_close_and_wags_the_tail():
    dog = Dog(person=(1.6, 0.0))
    cmds = dog.run("behave_greet", 250)
    assert dog.distance_to_person() < 0.85               # ha venido
    assert dog.st.get("dog") == "wag"
    wag = cmds[cmds[:, 0] == 0.0][:, 1]
    assert wag.max() > 0.2 and wag.min() < -0.2           # cola: a un lado y al otro
    assert dog.facing_person() < math.radians(20)


def test_console_stays_closer_than_greet():
    dog = Dog(person=(1.6, 0.0))
    dog.run("behave_console", 300)
    assert dog.distance_to_person() < 0.75
    assert dog.run("behave_console", 20)[:, 0].max() == 0.0   # y se queda quieto


def test_follow_backs_off_if_too_close():
    dog = Dog(person=(0.55, 0.0))
    dog.run("behave_follow", 150)
    assert 0.9 < dog.distance_to_person() + 0.18 < 1.3


def test_beside_goes_to_the_side_of_the_person():
    dog = Dog(person=(1.5, 0.0))
    dog.run("behave_beside", 400)
    px, py = dog.world_person
    side = math.degrees(abs(su.normalize_angle(
        math.atan2(dog.pose[1] - py, dog.pose[0] - px) - math.pi)))
    assert 45 < side < 100                                # a un lado, no delante
    assert dog.distance_to_person() < 0.8
    assert dog.facing_person() < math.radians(25)


def test_curious_tilts_its_head_then_sniffs_closer_in_steps():
    dog = Dog(person=(1.6, 0.0))
    cmds = dog.run("behave_curious", 400)
    first = cmds[:40]
    assert first[:, 0].max() == 0.0 and first[:, 1].max() > 0 and first[:, 1].min() < 0
    moving = cmds[:, 0] > 0
    assert moving.any() and (~moving[40:]).sum() > 20     # avanza y para (pasitos)
    assert dog.distance_to_person() < 0.85


def test_play_sways_without_moving_forward():
    cmds = Dog().run("behave_play", 150)
    assert cmds[:, 0].max() == 0.0
    assert cmds[:, 1].max() > 0.5 and cmds[:, 1].min() < -0.5


def test_hide_first_backs_off_looking_at_the_person():
    dog = Dog(person=(1.0, 0.0))
    cmd = dog.behave_hide()
    assert dog.st["phase"] == "backoff" and cmd.linear.x < 0


def test_sniff_wanders_but_stays_near_the_person():
    dog = Dog(person=(1.0, 0.0))
    dog.run("behave_sniff", 600)
    assert dog.distance_to_person() < dog.sniff_radius + 0.3
