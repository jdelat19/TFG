"""Reglas de cada gesto a partir de los puntos de MediaPipe Holistic.

Cada gesto es una clase con un método `check(results, image_shape)` que
devuelve True si el gesto aparece en el fotograma. `results` es la salida de
MediaPipe Holistic (pose_landmarks, face_landmarks, left/right_hand_landmarks)
e `image_shape` es (alto, ancho) de la imagen.

Si en un fotograma se cumplen varios gestos, gana el de mayor `priority`
(ver GestureDetector.detect_gestures).

Los umbrales no están en píxeles sino en proporción al tamaño de la persona
en la imagen: los del cuerpo en anchos de hombros (S, ~38 cm) y los de la
mano en tamaños de mano (muñeca - base del dedo corazón). Así un gesto se
reconoce igual con la webcam a 1 m que con la cámara del robot a 2-3 m, donde
la persona sale mucho más pequeña.

Para añadir un gesto: crear una subclase de BaseGesture (o de
HandShapeGesture si solo depende de la forma de la mano) y añadirla a
DEFAULT_GESTURES al final del fichero. Los índices de los landmarks del
cuerpo están en la tabla del README del paquete.
"""
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple

import numpy as np


# =============================================================================
# UTILIDADES GEOMÉTRICAS
# =============================================================================

def calculate_distance(point1: Tuple, point2: Tuple) -> float:
    """Distancia euclídea en píxeles; infinita si falta alguno de los puntos."""
    if point1 is None or point2 is None:
        return float("inf")
    return float(np.hypot(point1[0] - point2[0], point1[1] - point2[1]))


MIN_VISIBILITY = 0.5


def has_visibility(landmark) -> bool:
    """MediaPipe solo rellena `visibility` en los puntos del cuerpo: en los de
    las manos y la cara no viene (vale 0) y no hay que tenerlo en cuenta."""
    try:
        return landmark.HasField("visibility")
    except (AttributeError, ValueError):
        return hasattr(landmark, "visibility")   # objetos de prueba (SimpleNamespace)


def get_landmark_coords(landmarks, landmark_idx: int, image_shape: Tuple) -> Optional[Tuple]:
    """(x, y) en píxeles del landmark `landmark_idx`, o None si no se ha detectado.

    Los puntos del cuerpo traen `visibility`: si MediaPipe cree que el punto
    está tapado o fuera de la imagen (< MIN_VISIBILITY) se toma como no
    detectado, para no usar posiciones inventadas (p. ej. caderas tapadas
    por una mesa)."""
    if landmarks is None:
        return None
    try:
        landmark = landmarks.landmark[landmark_idx]
        if has_visibility(landmark) and landmark.visibility < MIN_VISIBILITY:
            return None
        h, w = image_shape
        return (int(landmark.x * w), int(landmark.y * h))
    except (IndexError, AttributeError):
        return None


def body_scale(results, image_shape) -> Optional[float]:
    """Ancho de hombros en píxeles (S), la unidad de los gestos del cuerpo."""
    ls = get_landmark_coords(results.pose_landmarks, 11, image_shape)
    rs = get_landmark_coords(results.pose_landmarks, 12, image_shape)
    if not ls or not rs:
        return None
    width = calculate_distance(ls, rs)
    return width if width > 10 else None


def hand_check_points(results, image_shape, ids=(0, 8, 12)):
    """Puntos (px) de las manos detectadas: por defecto muñeca y puntas de
    índice y corazón, por mano: [(muñeca, [puntos])]."""
    out = []
    for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
        if hand_landmarks:
            pts = [get_landmark_coords(hand_landmarks, i, image_shape) for i in ids]
            pts = [p for p in pts if p]
            if pts:
                out.append((get_landmark_coords(hand_landmarks, 0, image_shape), pts))
    return out


class BaseGesture(ABC):
    """Gesto con nombre (el que se publica en /human_state) y prioridad."""

    def __init__(self, name: str):
        self.name = name
        self.priority = 1

    @abstractmethod
    def check(self, results, image_shape: tuple) -> bool:
        """True si el gesto aparece en este fotograma."""


# =============================================================================
# GESTOS CORPORALES
# =============================================================================

class CrossedArmsGesture(BaseGesture):
    """Brazos cruzados: muñecas juntas (< 0.6 S) delante del tronco (entre los
    hombros y las caderas) y codos separados (> 0.9 S)."""

    def __init__(self):
        super().__init__("cruzar_brazos")
        self.priority = 4

    def check(self, results, image_shape):
        left_wrist = get_landmark_coords(results.pose_landmarks, 15, image_shape)
        right_wrist = get_landmark_coords(results.pose_landmarks, 16, image_shape)
        left_elbow = get_landmark_coords(results.pose_landmarks, 13, image_shape)
        right_elbow = get_landmark_coords(results.pose_landmarks, 14, image_shape)

        S = body_scale(results, image_shape)
        if not all([left_wrist, right_wrist, left_elbow, right_elbow, S]):
            return False

        # Cruzar brazos: muñecas cerca, codos separados
        wrists_close = calculate_distance(left_wrist, right_wrist) < 0.6 * S
        elbows_far = calculate_distance(left_elbow, right_elbow) > 0.9 * S
        # Las muñecas delante del tronco: por debajo de los hombros y, si se ven
        # las caderas, por encima de ellas
        shoulders_y = (get_landmark_coords(results.pose_landmarks, 11, image_shape)[1]
                       + get_landmark_coords(results.pose_landmarks, 12, image_shape)[1]) / 2
        hips = [get_landmark_coords(results.pose_landmarks, i, image_shape) for i in (23, 24)]
        bottom = (sum(h[1] for h in hips) / 2) if all(hips) else shoulders_y + 1.5 * S
        in_front = all(shoulders_y < w[1] < bottom for w in (left_wrist, right_wrist))

        return wrists_close and elbows_far and in_front

class OpenArmsGesture(BaseGesture):
    """Brazos abiertos: cada muñeca a más de 1 S de su hombro hacia fuera y por
    encima de la cintura (< 0.8 S por debajo de los hombros)."""

    def __init__(self):
        super().__init__("brazos_abiertos")

    def check(self, results, image_shape):
        left_wrist = get_landmark_coords(results.pose_landmarks, 15, image_shape)
        right_wrist = get_landmark_coords(results.pose_landmarks, 16, image_shape)
        left_shoulder = get_landmark_coords(results.pose_landmarks, 11, image_shape)
        right_shoulder = get_landmark_coords(results.pose_landmarks, 12, image_shape)

        S = body_scale(results, image_shape)
        if not all([left_wrist, right_wrist, left_shoulder, right_shoulder, S]):
            return False

        # Brazos extendidos hacia fuera, cada uno por su lado (no cruzados)
        out = 1 if left_shoulder[0] > right_shoulder[0] else -1   # lado del hombro izquierdo
        left_arm_extended = (left_wrist[0] - left_shoulder[0]) * out > 1.0 * S
        right_arm_extended = (right_shoulder[0] - right_wrist[0]) * out > 1.0 * S
        # Y manos por encima de la cintura
        hands_above_waist = (left_wrist[1] < left_shoulder[1] + 0.8 * S
                             and right_wrist[1] < right_shoulder[1] + 0.8 * S)

        return left_arm_extended and right_arm_extended and hands_above_waist

# =============================================================================
# GESTOS DE MANOS Y CARA
# =============================================================================

class ScratchNeckGesture(BaseGesture):
    """Rascarse el cuello: punta del índice o del corazón en la zona del cuello
    (centrada entre los hombros, de 0.5 S por encima a 0.15 S por debajo de
    la línea de los hombros y 0.3 S a cada lado)."""

    def __init__(self):
        super().__init__("rascarse_cuello")
        self.priority = 6

    def check(self, results, image_shape):
        left_shoulder = get_landmark_coords(results.pose_landmarks, 11, image_shape)
        right_shoulder = get_landmark_coords(results.pose_landmarks, 12, image_shape)
        S = body_scale(results, image_shape)
        if not left_shoulder or not right_shoulder or not S:
            return False

        cx = (left_shoulder[0] + right_shoulder[0]) / 2
        cy = (left_shoulder[1] + right_shoulder[1]) / 2
        for _, pts in hand_check_points(results, image_shape, ids=(8, 12)):
            for x, y in pts:
                if abs(x - cx) < 0.3 * S and cy - 0.5 * S <= y <= cy + 0.15 * S:
                    return True
        return False

class BiteNailsGesture(BaseGesture):
    """Morderse las uñas: alguna punta de dedo dentro de la caja de la boca
    (con un margen de 1/4 del ancho de la boca)."""

    def __init__(self):
        super().__init__("morderse_unas")
        self.priority = 9

    def check(self, results, image_shape):
        if not results.face_landmarks:
            return False

        # Landmarks de la boca
        mouth_ids = [61, 291, 13, 14]
        mouth_points = [
            get_landmark_coords(results.face_landmarks, idx, image_shape)
            for idx in mouth_ids
        ]

        if not all(mouth_points):
            return False

        # Bounding box de la boca
        # Caja de la boca con un margen de un cuarto de su ancho
        xs = [p[0] for p in mouth_points]
        ys = [p[1] for p in mouth_points]
        m = 0.25 * max(max(xs) - min(xs), 1)
        left, right = min(xs) - m, max(xs) + m
        top, bottom = min(ys) - m, max(ys) + m

        finger_tips = [4, 8, 12, 16, 20]

        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if not hand_landmarks:
                continue

            for idx in finger_tips:
                tip = get_landmark_coords(hand_landmarks, idx, image_shape)
                if not tip:
                    continue

                x, y = tip
                if left <= x <= right and top <= y <= bottom:
                    return True

        return False


class HandsFaceGesture(BaseGesture):
    """Manos en la cara: punta del índice o del corazón dentro de la caja de la
    cara (frente, mentón y mejillas, con un margen del 10% de su ancho)."""

    def __init__(self):
        super().__init__("manos_en_cara")
        self.priority = 6

    def check(self, results, image_shape):
        if not results.face_landmarks:
            return False

        face_points_ids = [10, 152, 234, 454]  # frente, mentón, mejillas
        face_coords = [get_landmark_coords(results.face_landmarks, idx, image_shape)
                       for idx in face_points_ids]

        if not all(face_coords):
            return False

        x_coords = [pt[0] for pt in face_coords]
        y_coords = [pt[1] for pt in face_coords]
        m = 0.1 * max(max(x_coords) - min(x_coords), 1)
        left, right = min(x_coords) - m, max(x_coords) + m
        top, bottom = min(y_coords) - m, max(y_coords) + m

        for _, pts in hand_check_points(results, image_shape, ids=(8, 12)):
            for x, y in pts:
                if left <= x <= right and top <= y <= bottom:
                    return True
        return False


class TouchHeadGesture(BaseGesture):
    """Tocarse la cabeza: la muñeca por encima de los hombros y la muñeca o una
    punta de dedo a menos de 0.6 S del centro de la cabeza (0.25 S por encima
    de la nariz). Con la cara de frente, manos_en_cara (más prioridad) gana."""

    def __init__(self):
        super().__init__("tocarse_cabeza")
        self.priority = 5

    def check(self, results, image_shape):
        nose = get_landmark_coords(results.pose_landmarks, 0, image_shape)
        ls = get_landmark_coords(results.pose_landmarks, 11, image_shape)
        rs = get_landmark_coords(results.pose_landmarks, 12, image_shape)
        S = body_scale(results, image_shape)
        if not nose or not ls or not rs or not S:
            return False
        head = (nose[0], nose[1] - 0.25 * S)
        shoulders_y = (ls[1] + rs[1]) / 2

        for wrist, pts in hand_check_points(results, image_shape):
            if wrist is None or wrist[1] > shoulders_y:
                continue   # mano por debajo de los hombros: no llega a la cabeza
            if any(calculate_distance(p, head) < 0.6 * S for p in pts):
                return True
        return False

# =============================================================================
# GESTOS FACIALES
# =============================================================================

class HeadTiltGesture(BaseGesture):
    """Cabeza inclinada: la línea entre los ojos tiene una pendiente mayor de 0.3 (~17º)."""

    def __init__(self):
        super().__init__("cabeza_inclinada")
        self.priority = 9

    def check(self, results, image_shape):
        left_eye = get_landmark_coords(results.face_landmarks, 33, image_shape)
        right_eye = get_landmark_coords(results.face_landmarks, 263, image_shape)

        if not all([left_eye, right_eye]):
            return False

        # Calcular inclinación basada en la posición de los ojos
        eye_slope = abs((right_eye[1] - left_eye[1]) / (right_eye[0] - left_eye[0] + 0.001))
        return eye_slope > 0.3

# =============================================================================
# GESTOS PERSONALIZADOS
# =============================================================================

class HandsTogetherGesture(BaseGesture):
    """Manos juntas: las dos muñecas a menos de 0.45 S."""

    def __init__(self):
        super().__init__("manos_juntas")

    def check(self, results, image_shape):
        left_wrist = get_landmark_coords(results.pose_landmarks, 15, image_shape)
        right_wrist = get_landmark_coords(results.pose_landmarks, 16, image_shape)
        S = body_scale(results, image_shape)

        if left_wrist and right_wrist and S:
            return calculate_distance(left_wrist, right_wrist) < 0.45 * S

        return False

class HandsOnHipsGesture(BaseGesture):
    """Manos en las caderas: cada muñeca a menos de 0.5 S de su cadera."""

    def __init__(self):
        super().__init__("manos_en_caderas")

    def check(self, results, image_shape):
        lw = get_landmark_coords(results.pose_landmarks, 15, image_shape)
        rw = get_landmark_coords(results.pose_landmarks, 16, image_shape)
        lh = get_landmark_coords(results.pose_landmarks, 23, image_shape)
        rh = get_landmark_coords(results.pose_landmarks, 24, image_shape)
        S = body_scale(results, image_shape)
        if not all([lw, rw, lh, rh, S]):
            return False
        return calculate_distance(lw, lh) < 0.5 * S and calculate_distance(rw, rh) < 0.5 * S

# =============================================================================
# GESTOS POR FORMA DE LA MANO
# =============================================================================
# Índices de la mano en MediaPipe: 0 muñeca, pulgar 1-4, índice 5-8,
# corazón 9-12, anular 13-16, meñique 17-20 (MCP, PIP, DIP, punta).
# Se comparan distancias entre landmarks, así que no depende de si la mano
# está girada.

FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}


def hand_points(hand_landmarks, image_shape):
    """Los 21 puntos de la mano en píxeles, o None si falta alguno."""
    if not hand_landmarks:
        return None
    pts = [get_landmark_coords(hand_landmarks, i, image_shape) for i in range(21)]
    return pts if all(pts) else None


def hand_size(pts):
    """Distancia muñeca - base del dedo corazón, sirve de escala de la mano."""
    return max(calculate_distance(pts[0], pts[9]), 1.0)


def finger_states(pts):
    """Qué dedos están extendidos.

    Un dedo está extendido si su punta está más lejos de la muñeca que su
    articulación central. El pulgar, si su punta está más lejos de la base
    del meñique que su articulación IP.
    """
    states = {
        name: calculate_distance(pts[0], pts[tip]) > 1.1 * calculate_distance(pts[0], pts[pip])
        for name, (pip, tip) in FINGERS.items()
    }
    states["thumb"] = calculate_distance(pts[4], pts[17]) > 1.1 * calculate_distance(pts[3], pts[17])
    return states


class HandShapeGesture(BaseGesture):
    """Gesto que depende solo de la forma de una mano (cualquiera de las dos)."""

    def __init__(self, name, priority=3):
        super().__init__(name)
        self.priority = priority

    def check(self, results, image_shape):
        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            pts = hand_points(hand_landmarks, image_shape)
            if pts and self.check_hand(pts, finger_states(pts)):
                return True
        return False

    def check_hand(self, pts, fingers):
        raise NotImplementedError


class FistGesture(HandShapeGesture):
    """Puño: ningún dedo extendido."""

    def __init__(self):
        super().__init__("puño", priority=2)

    def check_hand(self, pts, fingers):
        return not any(fingers.values())


class OpenHandGesture(HandShapeGesture):
    """Mano abierta: los cinco dedos extendidos."""

    def __init__(self):
        super().__init__("mano_abierta", priority=2)

    def check_hand(self, pts, fingers):
        return all(fingers.values())


class OkGesture(HandShapeGesture):
    """OK: pulgar e índice tocándose y los otros tres dedos extendidos."""

    def __init__(self):
        super().__init__("ok")

    def check_hand(self, pts, fingers):
        thumb_index_touch = calculate_distance(pts[4], pts[8]) < 0.35 * hand_size(pts)
        return thumb_index_touch and fingers["middle"] and fingers["ring"] and fingers["pinky"]


class RockGesture(HandShapeGesture):
    """Cuernos: índice y meñique extendidos, corazón y anular doblados."""

    def __init__(self):
        super().__init__("cuernos")

    def check_hand(self, pts, fingers):
        return (fingers["index"] and fingers["pinky"]
                and not fingers["middle"] and not fingers["ring"])


class CallMeGesture(HandShapeGesture):
    """Llámame: pulgar y meñique extendidos, el resto doblados."""

    def __init__(self):
        super().__init__("llamame")

    def check_hand(self, pts, fingers):
        return (fingers["thumb"] and fingers["pinky"]
                and not fingers["index"] and not fingers["middle"] and not fingers["ring"])


class ThumbsDownGesture(HandShapeGesture):
    """Pulgar abajo: solo el pulgar extendido y apuntando hacia abajo."""

    def __init__(self):
        super().__init__("pulgar_abajo")

    def check_hand(self, pts, fingers):
        others_folded = not any(fingers[f] for f in FINGERS)
        # En la imagen la y crece hacia abajo
        lowest_knuckle = max(pts[i][1] for i in (5, 9, 13, 17))
        thumb_down = pts[4][1] > lowest_knuckle + 0.3 * hand_size(pts) and pts[4][1] > pts[3][1]
        return fingers["thumb"] and others_folded and thumb_down


class ThumbsUpGesture(HandShapeGesture):
    """Pulgar arriba: solo el pulgar extendido y apuntando hacia arriba."""

    def __init__(self):
        super().__init__("pulgar_arriba", priority=1)

    def check_hand(self, pts, fingers):
        others_folded = not any(fingers[f] for f in FINGERS)
        highest_knuckle = min(pts[i][1] for i in (5, 9, 13, 17))
        thumb_up = pts[4][1] < highest_knuckle - 0.3 * hand_size(pts) and pts[4][1] < pts[3][1]
        return fingers["thumb"] and others_folded and thumb_up


class PointingGesture(HandShapeGesture):
    """Señalar: solo el índice extendido (corazón, anular y meñique doblados)."""

    def __init__(self):
        super().__init__("señalar", priority=1)

    def check_hand(self, pts, fingers):
        return (fingers["index"] and not fingers["middle"] and not fingers["ring"]
                and not fingers["pinky"])


class PeaceSignGesture(HandShapeGesture):
    """Seña de paz: índice y corazón extendidos, anular y meñique doblados."""

    def __init__(self):
        super().__init__("paz", priority=1)

    def check_hand(self, pts, fingers):
        return (fingers["index"] and fingers["middle"]
                and not fingers["ring"] and not fingers["pinky"])


class WaveGesture(BaseGesture):
    """Mano abierta moviéndose de lado a lado."""

    def __init__(self, history=20):
        super().__init__("saludar")
        self.priority = 4
        self.wrist_x = {"left": deque(maxlen=history), "right": deque(maxlen=history)}

    def check(self, results, image_shape):
        waving = False
        for side, hand_landmarks in [("left", results.left_hand_landmarks),
                                     ("right", results.right_hand_landmarks)]:
            pts = hand_points(hand_landmarks, image_shape)
            if not pts or not all(finger_states(pts).values()):
                self.wrist_x[side].clear()
                continue
            self.wrist_x[side].append(pts[0][0])
            waving = waving or self.is_waving(self.wrist_x[side], hand_size(pts))
        return waving

    @staticmethod
    def is_waving(xs, size):
        if len(xs) < 10 or max(xs) - min(xs) < 0.8 * size:
            return False
        # Contar cambios de sentido, ignorando movimientos pequeños
        direction_changes, last_sign = 0, 0
        for a, b in zip(xs, list(xs)[1:]):
            if abs(b - a) < 0.1 * size:
                continue
            sign = 1 if b > a else -1
            if last_sign and sign != last_sign:
                direction_changes += 1
            last_sign = sign
        return direction_changes >= 2

# =============================================================================
# LISTA DE TODOS LOS GESTOS DISPONIBLES
# =============================================================================

DEFAULT_GESTURES = [
    # Gestos corporales
    CrossedArmsGesture(),
    OpenArmsGesture(),
    HandsOnHipsGesture(),
    HandsTogetherGesture(),

    # Gestos de manos y cara
    ScratchNeckGesture(),
    BiteNailsGesture(),
    HandsFaceGesture(),
    TouchHeadGesture(),

    # Gestos faciales
    HeadTiltGesture(),

    # Gestos por forma de la mano
    ThumbsUpGesture(),
    PointingGesture(),
    PeaceSignGesture(),
    FistGesture(),
    OpenHandGesture(),
    WaveGesture(),
    OkGesture(),
    RockGesture(),
    CallMeGesture(),
    ThumbsDownGesture(),
]
