#!/usr/bin/env python3
"""Pruebas de gestures.py con manos y cuerpos sintéticos (sin cámara)."""
import math
import os
import sys
from types import SimpleNamespace

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
import gestures as g

IMAGE_SHAPE = (480, 640)  # (alto, ancho)
WRIST = (320, 300)

# Base de cada dedo relativa a la muñeca (mano vertical, dedos hacia arriba)
KNUCKLES = {"index": (-30, -100), "middle": (-10, -105), "ring": (10, -100), "pinky": (30, -90)}
FINGER_IDS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
              "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def make_hand(extended=(), thumb="folded", angle=0.0, offset=(0, 0)):
    """Devuelve los 21 puntos (px) de una mano.

    extended: dedos extendidos ("index", "middle", "ring", "pinky")
    thumb: "folded", "out" (hacia el lado) o "touch_index" (círculo de OK)
    angle: giro de la mano alrededor de la muñeca (radianes)
    """
    pts = [None] * 21
    pts[0] = (0, 0)
    for name, (mcp, pip, dip, tip) in FINGER_IDS.items():
        kx, ky = KNUCKLES[name]
        pts[mcp] = (kx, ky)
        if name in extended:
            pts[pip], pts[dip], pts[tip] = (kx, ky - 35), (kx, ky - 60), (kx, ky - 80)
        else:
            pts[pip], pts[dip], pts[tip] = (kx, ky - 30), (kx + 3, ky - 10), (kx + 5, ky + 10)

    pts[1], pts[2] = (-30, -20), (-50, -45)
    if thumb == "out":
        pts[3], pts[4] = (-75, -65), (-100, -80)
    elif thumb == "touch_index":
        # Índice doblado hacia el pulgar para cerrar el círculo
        pts[6], pts[7], pts[8] = (-45, -125), (-55, -110), (-58, -95)
        pts[3], pts[4] = (-60, -75), (-60, -90)
    else:
        pts[3], pts[4] = (-35, -65), (-5, -70)

    c, s = math.cos(angle), math.sin(angle)
    return [(WRIST[0] + offset[0] + c * x - s * y, WRIST[1] + offset[1] + s * x + c * y)
            for x, y in pts]


def to_results(pts, side="right"):
    h, w = IMAGE_SHAPE
    lm = SimpleNamespace(landmark=[SimpleNamespace(x=x / w, y=y / h) for x, y in pts])
    return SimpleNamespace(
        left_hand_landmarks=lm if side == "left" else None,
        right_hand_landmarks=lm if side == "right" else None,
        pose_landmarks=None, face_landmarks=None)


def winner(results, gestures):
    """Mismo criterio que GestureDetector.detect_gestures: el de mayor prioridad."""
    detected = [gest for gest in gestures if gest.check(results, IMAGE_SHAPE)]
    return max(detected, key=lambda gest: gest.priority).name if detected else "Ninguno"


def fresh_gestures():
    return [type(gest)() for gest in g.DEFAULT_GESTURES]


ALL = ("index", "middle", "ring", "pinky")
THUMB_DOWN_ANGLE = math.radians(-128)  # gira la mano para que el pulgar apunte abajo

CASES = {
    "puño": dict(),
    "mano_abierta": dict(extended=ALL, thumb="out"),
    "ok": dict(extended=("middle", "ring", "pinky"), thumb="touch_index"),
    "cuernos": dict(extended=("index", "pinky")),
    "llamame": dict(extended=("pinky",), thumb="out"),
    "pulgar_abajo": dict(thumb="out", angle=THUMB_DOWN_ANGLE),
    "pulgar_arriba": dict(thumb="out", angle=math.radians(51)),
    "señalar": dict(extended=("index",)),
    "paz": dict(extended=("index", "middle")),
}


def test_finger_states():
    states = g.finger_states(make_hand(extended=("index", "pinky"), thumb="out"))
    assert states == {"index": True, "middle": False, "ring": False, "pinky": True, "thumb": True}
    assert not any(g.finger_states(make_hand()).values())


def test_each_hand_shape_is_recognized():
    for expected, kwargs in CASES.items():
        for side in ("left", "right"):
            got = winner(to_results(make_hand(**kwargs), side), fresh_gestures())
            assert got == expected, f"{expected} ({side}) detectado como {got}"


def test_hand_shapes_work_when_rotated():
    for expected, kwargs in CASES.items():
        if expected in ("pulgar_abajo", "pulgar_arriba"):
            continue  # depende de la orientación a propósito
        for deg in (-30, 25):
            hand = make_hand(**dict(kwargs, angle=math.radians(deg)))
            got = winner(to_results(hand), fresh_gestures())
            assert got == expected, f"{expected} girado {deg}º detectado como {got}"


def test_thumb_sideways_is_not_thumbs_down():
    hand = make_hand(thumb="out")  # pulgar hacia el lado, no hacia abajo
    assert not g.ThumbsDownGesture().check(to_results(hand), IMAGE_SHAPE)


def test_wave_needs_side_to_side_motion():
    gestures = fresh_gestures()
    open_hand = dict(extended=ALL, thumb="out")
    for _ in range(20):
        still = winner(to_results(make_hand(**open_hand)), gestures)
    assert still == "mano_abierta"

    gestures = fresh_gestures()
    for i in range(20):
        dx = 60 * math.sin(i * math.pi / 4)
        got = winner(to_results(make_hand(**open_hand, offset=(dx, 0))), gestures)
    assert got == "saludar"


# ---------------------------------------------------------------------------
# Gestos corporales con un cuerpo sintético (33 puntos de MediaPipe Pose)
# ---------------------------------------------------------------------------
BODY = {0: (320, 100),                       # nariz
        11: (380, 200), 12: (260, 200),      # hombros (izquierdo a la derecha de la imagen)
        13: (420, 300), 14: (220, 300),      # codos
        15: (440, 470), 16: (200, 470),      # muñecas: brazos caídos, separados del cuerpo
        23: (360, 400), 24: (280, 400)}      # caderas


def body_results(scale=1.0, hands=(), **moved):
    """Cuerpo en reposo con algunos puntos movidos (p. ej. body_results(w15=(330, 280))).

    `scale` encoge la persona hacia el centro de la imagen (0.5 = el doble de
    lejos). `hands`: muñecas en px (del cuerpo sin escalar) donde poner una mano
    con los dedos hacia arriba, como la que daría MediaPipe Hands."""
    pts = dict(BODY)
    for key, xy in moved.items():
        pts[int(key[1:])] = xy
    h, w = IMAGE_SHAPE
    sc = lambda p: (w / 2 + (p[0] - w / 2) * scale, h / 2 + (p[1] - h / 2) * scale)
    lm = [SimpleNamespace(x=sc(pts.get(i, (0, 0)))[0] / w, y=sc(pts.get(i, (0, 0)))[1] / h)
          for i in range(33)]
    hand_lms = []
    for wrist in hands:
        # Mano abierta con los dedos hacia arriba, del tamaño que toca a esa distancia
        cx, cy = sc(wrist)
        hand = [(cx + (x - WRIST[0]) * 0.6 * scale, cy + (y - WRIST[1]) * 0.6 * scale)
                for x, y in make_hand(extended=ALL)]
        hand_lms.append(SimpleNamespace(landmark=[SimpleNamespace(x=x / w, y=y / h)
                                                  for x, y in hand]))
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=lm), face_landmarks=None,
                           left_hand_landmarks=hand_lms[0] if hand_lms else None,
                           right_hand_landmarks=hand_lms[1] if len(hand_lms) > 1 else None)


def test_resting_body_has_no_gesture():
    assert winner(body_results(), fresh_gestures()) == "Ninguno"


def test_crossed_arms():
    # Muñecas juntas delante del pecho y codos separados
    results = body_results(w15=(300, 280), w16=(340, 280))
    assert g.CrossedArmsGesture().check(results, IMAGE_SHAPE)
    # Cruzar los brazos (prioridad 4) gana a manos juntas (prioridad 1)
    assert winner(results, fresh_gestures()) == "cruzar_brazos"


def test_hands_on_hips():
    results = body_results(w15=(370, 390), w16=(270, 390))
    assert g.HandsOnHipsGesture().check(results, IMAGE_SHAPE)


def test_distance_helpers():
    assert g.calculate_distance((0, 0), (3, 4)) == 5.0
    assert g.calculate_distance(None, (3, 4)) == float("inf")
    assert g.get_landmark_coords(None, 0, IMAGE_SHAPE) is None


def test_body_gestures_work_with_a_person_far_away():
    # Con la cámara del robot la persona sale pequeña: los umbrales escalan con
    # el ancho de hombros, así que los gestos se reconocen igual
    for scale in (1.0, 0.5, 0.35):
        assert winner(body_results(scale), fresh_gestures()) == "Ninguno", scale
        crossed = body_results(scale, w15=(300, 280), w16=(340, 280))
        assert winner(crossed, fresh_gestures()) == "cruzar_brazos", scale
        hips = body_results(scale, w15=(370, 390), w16=(270, 390))
        assert winner(hips, fresh_gestures()) == "manos_en_caderas", scale
        open_arms = body_results(scale, w15=(540, 220), w16=(100, 220))
        assert winner(open_arms, fresh_gestures()) == "brazos_abiertos", scale


def test_hands_on_hips_far_away_is_not_touching_the_head():
    # El caso de la cámara del robot: persona pequeña y manos en las caderas.
    # Antes "tocarse_cabeza" (muñeca a < 120 px de la nariz) ganaba
    results = body_results(0.35, hands=[(370, 390), (270, 390)], w15=(370, 390), w16=(270, 390))
    assert not g.TouchHeadGesture().check(results, IMAGE_SHAPE)
    assert winner(results, fresh_gestures()) == "manos_en_caderas"


def test_touch_head_needs_the_hand_on_the_head():
    for scale in (1.0, 0.4):
        on_head = body_results(scale, hands=[(330, 60)], w15=(330, 60))
        assert g.TouchHeadGesture().check(on_head, IMAGE_SHAPE), scale
        on_chest = body_results(scale, hands=[(330, 260)], w15=(330, 260))
        assert not g.TouchHeadGesture().check(on_chest, IMAGE_SHAPE), scale


def test_hidden_landmarks_are_ignored():
    # Caderas tapadas (visibility baja): no hay manos en las caderas
    results = body_results(w15=(370, 390), w16=(270, 390))
    for i in (23, 24):
        results.pose_landmarks.landmark[i].visibility = 0.1
    assert not g.HandsOnHipsGesture().check(results, IMAGE_SHAPE)


def test_mediapipe_hand_landmarks_without_visibility_are_used():
    # MediaPipe no rellena `visibility` en las manos ni en la cara (vale 0): no
    # tiene que descartarlas como si estuvieran tapadas
    import pytest
    landmark_pb2 = pytest.importorskip("mediapipe.framework.formats.landmark_pb2")
    h, w = IMAGE_SHAPE
    hand = landmark_pb2.NormalizedLandmarkList()
    for x, y in make_hand(extended=("index",)):
        hand.landmark.add(x=x / w, y=y / h)
    results = SimpleNamespace(left_hand_landmarks=None, right_hand_landmarks=hand,
                              pose_landmarks=None, face_landmarks=None)
    assert winner(results, fresh_gestures()) == "señalar"
    # En el cuerpo sí cuenta: un punto con visibility baja se ignora
    pose = landmark_pb2.NormalizedLandmarkList()
    pose.landmark.add(x=0.5, y=0.5, visibility=0.1)
    assert g.get_landmark_coords(pose, 0, IMAGE_SHAPE) is None
