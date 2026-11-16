"""Reconocimiento de personas por la cara: vector facial (FaceNet) + SVM.

1. FaceNet (InceptionResnetV1 entrenada con VGGFace2, de facenet-pytorch)
   convierte una cara en un vector de 512 números de norma 1. Caras de la
   misma persona dan vectores parecidos (coseno alto) y de personas distintas,
   vectores alejados.
2. Una SVM (máquina de vectores de soporte, scikit-learn) aprende a separar
   los vectores de las personas registradas.
3. Rechazo de desconocidos: la SVM siempre elige a alguien, así que además se
   exige que el vector se parezca (coseno >= `min_similarity`) a la media de
   los vectores de esa persona. Si no, es "desconocido".

Con una sola persona registrada no hay SVM (hacen falta dos clases) y solo se
usa el parecido con su media.

Los vectores se guardan en ~/.tfg_ia/caras/<nombre>.npy. Son datos
biométricos: se quedan en este ordenador y se borran con FaceRecognizer.delete.
"""
import os

import cv2
import numpy as np

FACES_DIR = os.path.expanduser("~/.tfg_ia/caras")
UNKNOWN = "desconocido"


class FaceEmbedder:
    """Cara (recorte BGR) -> vector de 512 números con FaceNet."""

    size = 160

    def __init__(self):
        # Se importa aquí: torch tarda en cargar y solo hace falta si se usa
        import torch
        from facenet_pytorch import InceptionResnetV1
        self.torch = torch
        self.model = InceptionResnetV1(pretrained="vggface2").eval()

    def embed(self, face_bgr):
        if face_bgr is None or face_bgr.size == 0:
            return None
        face = cv2.cvtColor(cv2.resize(face_bgr, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        # Mismo preprocesado que facenet-pytorch (fixed_image_standardization)
        x = (face.astype(np.float32) - 127.5) / 128.0
        x = self.torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
        with self.torch.no_grad():
            v = self.model(x)[0].numpy()
        return v / np.linalg.norm(v)


def crop(frame, box, margin=0.15):
    """Recorta la cara del cuadro (x0, y0, x1, y1) con un margen alrededor."""
    if box is None:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return frame[y0:y1, x0:x1]


class FaceRecognizer:
    """Personas registradas y su clasificador SVM."""

    def __init__(self, directory=FACES_DIR, min_similarity=0.55, min_probability=0.5):
        self.directory = directory
        self.min_similarity = min_similarity
        self.min_probability = min_probability
        self.vectors = {}     # nombre -> array (n, 512)
        self.centroids = {}   # nombre -> vector medio normalizado
        self.svm = None
        self.reload()

    @property
    def people(self):
        return sorted(self.vectors)

    def reload(self):
        self.vectors = {}
        if os.path.isdir(self.directory):
            for f in sorted(os.listdir(self.directory)):
                if f.endswith(".npy"):
                    v = np.load(os.path.join(self.directory, f))
                    if len(v):
                        self.vectors[f[:-4]] = v
        self.train()

    def train(self):
        self.centroids = {}
        for name, v in self.vectors.items():
            c = v.mean(axis=0)
            self.centroids[name] = c / np.linalg.norm(c)
        self.svm = None
        if len(self.vectors) >= 2:
            from sklearn.svm import SVC
            X = np.vstack(list(self.vectors.values()))
            y = np.concatenate([[n] * len(v) for n, v in self.vectors.items()])
            self.svm = SVC(kernel="linear", probability=True, class_weight="balanced",
                           random_state=0).fit(X, y)

    def register(self, name, vectors):
        """Guarda (o amplía) los vectores de una persona y reentrena la SVM."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if name in self.vectors:
            vectors = np.vstack([self.vectors[name], vectors])
        os.makedirs(self.directory, exist_ok=True)
        np.save(os.path.join(self.directory, name + ".npy"), vectors)
        self.vectors[name] = vectors
        self.train()

    def delete(self, name):
        path = os.path.join(self.directory, name + ".npy")
        if os.path.isfile(path):
            os.remove(path)
        self.vectors.pop(name, None)
        self.train()

    def identify(self, vector):
        """(nombre, confianza). nombre es UNKNOWN si no se parece a nadie
        registrado y None si no hay nadie registrado."""
        if vector is None or not self.vectors:
            return None, 0.0
        if self.svm is not None:
            proba = self.svm.predict_proba([vector])[0]
            i = int(np.argmax(proba))
            name, p = self.svm.classes_[i], float(proba[i])
            if p < self.min_probability:
                return UNKNOWN, p
        else:
            name = next(iter(self.vectors))
        similarity = float(vector @ self.centroids[name])
        if similarity < self.min_similarity:
            return UNKNOWN, similarity
        return name, similarity
