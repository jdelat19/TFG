#!/usr/bin/env python3
"""Registra a una persona para la IA personalizada (no necesita ROS).

Abre la webcam, toma `--samples` vectores faciales (FaceNet) mientras la
persona mueve un poco la cabeza y los guarda en ~/.tfg_ia/caras/<nombre>.npy.
Después reentrena la SVM con todas las personas registradas.

Uso:
  register_person.py NOMBRE            registra (o amplía) a NOMBRE
  register_person.py --list            personas registradas
  register_person.py --delete NOMBRE   borra su cara y lo que ha aprendido de ella
"""
import argparse
import os
import sys
import time

import cv2

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from face_id import FaceEmbedder, FaceRecognizer, crop
from personal_ai import Profile, safe_name

HINTS = ["Mira a la camara", "Gira un poco a la izquierda", "Gira un poco a la derecha",
         "Sube un poco la barbilla", "Baja un poco la barbilla", "Sonrie", "Pon cara seria"]


def capture(name, samples, camera, period=0.3):
    import mediapipe as mp
    from gesture_detector import GestureDetector

    embedder = FaceEmbedder()
    cap = cv2.VideoCapture(camera)
    vectors, last = [], 0.0
    with mp.solutions.face_mesh.FaceMesh(max_num_faces=1) as mesh:
        while len(vectors) < samples:
            ok, frame = cap.read()
            if not ok:
                print("No se puede leer la cámara")
                break
            frame = cv2.flip(frame, 1)
            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = result.multi_face_landmarks
            box = GestureDetector.face_box(faces[0], frame.shape[:2]) if faces else None
            now = time.time()
            if box is not None and now - last > period:
                v = embedder.embed(crop(frame, box))
                if v is not None:
                    vectors.append(v)
                    last = now
            view = frame.copy()
            if box is not None:
                cv2.rectangle(view, box[:2], box[2:], (0, 200, 0), 2)
            hint = HINTS[min(len(vectors) * len(HINTS) // samples, len(HINTS) - 1)]
            cv2.putText(view, f"{name}: {len(vectors)}/{samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(view, hint if box is not None else "No te veo la cara",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(view, "Esc: cancelar", (10, view.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("Registrar persona", view)
            if cv2.waitKey(1) & 0xFF == 27:
                vectors = []
                break
    cap.release()
    cv2.destroyAllWindows()
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", nargs="?", help="nombre de la persona")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--delete", metavar="NOMBRE")
    args = parser.parse_args(rospy_free_argv())

    recognizer = FaceRecognizer()
    if args.list:
        print("\n".join(recognizer.people) or "Nadie registrado")
        return
    if args.delete:
        name = safe_name(args.delete)
        recognizer.delete(name)
        profile = Profile.path(name)
        if os.path.isfile(profile):
            os.remove(profile)
        print(f"Borrados la cara y el perfil de {name}")
        return
    if not args.name:
        parser.error("falta el nombre")

    name = safe_name(args.name)
    vectors = capture(name, args.samples, args.camera)
    if len(vectors) < args.samples // 2:
        print("Registro cancelado")
        sys.exit(1)
    recognizer.register(name, vectors)
    print(f"{name} registrado con {len(vectors)} muestras. "
          f"Personas: {', '.join(recognizer.people)}")


def rospy_free_argv():
    """Quita los argumentos que añade roslaunch/rosrun (__name:=..., etc.)."""
    return [a for a in sys.argv[1:] if ":=" not in a]


if __name__ == "__main__":
    main()
