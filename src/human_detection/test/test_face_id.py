#!/usr/bin/env python3
"""Pruebas del reconocimiento de personas (face_id.py) con vectores sintéticos.

No cargan FaceNet: se generan vectores de 512 números agrupados alrededor de
un "centro" por persona, como los que da FaceNet para caras de la misma
persona (coseno ~0.7-0.9 entre ellas y ~0 con las demás).
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from face_id import UNKNOWN, FaceRecognizer


def person_vectors(rng, n=20, spread=0.5):
    center = rng.normal(size=512)
    center /= np.linalg.norm(center)

    def sample(k):
        v = center + spread * rng.normal(size=(k, 512)) / np.sqrt(512)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return sample(n), sample


def test_nobody_registered(tmp_path):
    assert FaceRecognizer(str(tmp_path)).identify(np.ones(512) / np.sqrt(512)) == (None, 0.0)


def test_one_person_uses_similarity(tmp_path):
    rng = np.random.default_rng(0)
    ana, more_ana = person_vectors(rng)
    _, stranger = person_vectors(rng)
    rec = FaceRecognizer(str(tmp_path))
    rec.register("ana", ana)
    assert rec.svm is None
    assert rec.identify(more_ana(1)[0])[0] == "ana"
    assert rec.identify(stranger(1)[0])[0] == UNKNOWN


def test_svm_tells_people_apart_and_rejects_strangers(tmp_path):
    rng = np.random.default_rng(1)
    rec = FaceRecognizer(str(tmp_path))
    samplers = {}
    for name in ("ana", "luis", "marta"):
        vectors, samplers[name] = person_vectors(rng)
        rec.register(name, vectors)
    assert rec.svm is not None and rec.people == ["ana", "luis", "marta"]
    for name, sample in samplers.items():
        hits = [rec.identify(v)[0] == name for v in sample(20)]
        assert np.mean(hits) >= 0.95, name
    _, stranger = person_vectors(rng)
    assert all(rec.identify(v)[0] == UNKNOWN for v in stranger(20))


def test_register_persists_and_delete_forgets(tmp_path):
    rng = np.random.default_rng(2)
    rec = FaceRecognizer(str(tmp_path))
    for name in ("ana", "luis"):
        rec.register(name, person_vectors(rng)[0])
    assert FaceRecognizer(str(tmp_path)).people == ["ana", "luis"]
    rec.delete("luis")
    assert FaceRecognizer(str(tmp_path)).people == ["ana"]
    assert rec.svm is None
