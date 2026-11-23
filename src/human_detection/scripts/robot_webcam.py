#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publica la webcam USB conectada al portátil del TurtleBot2.

Corre EN EL PORTÁTIL DEL ROBOT: run.sh lo copia allí (~/tfg_webcam.py) y lo
arranca por SSH. No depende del paquete human_detection ni de usb_cam: solo
rospy y OpenCV, y funciona con Python 2 o 3 (según la versión de ROS del robot).

Busca la webcam entre /dev/video* descartando la cámara de profundidad del
robot (Astra, Kinect, Xtion... por su nombre en /sys/class/video4linux) y
publica la imagen en JPEG, que pesa ~20 veces menos por WiFi que en crudo.

Salida:  /webcam/image_raw/compressed (sensor_msgs/CompressedImage)

Parámetros:
  ~device   /dev/videoN a usar (por defecto, la primera webcam que no sea de profundidad)
  ~width, ~height   resolución pedida a la cámara (640 x 480)
  ~rate     imágenes por segundo (15)
  ~quality  calidad JPEG (80)
"""
import glob
import os
import re

import cv2
import rospy
from sensor_msgs.msg import CompressedImage

TOPIC = "/webcam/image_raw/compressed"
# Cámaras de profundidad del TurtleBot2 (su parte RGB también sale como /dev/video)
DEPTH_CAMERAS = re.compile(r"astra|orbbec|kinect|xtion|primesense|depth|realsense", re.I)
CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT = 3, 4   # igual en OpenCV 2, 3 y 4


def video_name(device):
    try:
        with open("/sys/class/video4linux/%s/name" % os.path.basename(device)) as f:
            return f.read().strip()
    except (IOError, OSError):
        return ""


def device_index(device):
    digits = re.sub(r"\D", "", device)
    return int(digits) if digits else 0


def candidates(device=""):
    """[(dispositivo, nombre)] a probar, en orden."""
    if device:
        return [(device, video_name(device))]
    devices = sorted(glob.glob("/dev/video*"), key=device_index)
    return [(d, video_name(d)) for d in devices if not DEPTH_CAMERAS.search(video_name(d))]


def open_camera(device, width, height):
    """(VideoCapture, dispositivo, nombre) de la primera que da imagen, o (None, ...)."""
    for dev, name in candidates(device):
        cap = cv2.VideoCapture(device_index(dev))
        if cap.isOpened():
            cap.set(CAP_PROP_FRAME_WIDTH, width)
            cap.set(CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, dev, name
        cap.release()   # p. ej. el nodo de metadatos que crean las webcams UVC
    return None, None, None


def main():
    rospy.init_node("robot_webcam")
    device = rospy.get_param("~device", "")
    width, height = rospy.get_param("~width", 640), rospy.get_param("~height", 480)
    quality = int(rospy.get_param("~quality", 80))
    pub = rospy.Publisher(TOPIC, CompressedImage, queue_size=1)
    rate = rospy.Rate(rospy.get_param("~rate", 15))
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]

    cap = None
    while not rospy.is_shutdown():
        if cap is None:
            cap, dev, name = open_camera(device, width, height)
            if cap is None:
                found = ", ".join("%s (%s)" % c for c in candidates()) or "ninguna"
                rospy.logwarn_throttle(10, "No encuentro la webcam. Cámaras sin profundidad: %s"
                                       % found)
                rospy.sleep(2.0)
                continue
            rospy.loginfo("Webcam %s (%s) publicada en %s" % (dev, name or "sin nombre", TOPIC))
        ok, frame = cap.read()
        if not ok or frame is None:
            rospy.logwarn("La webcam ha dejado de dar imagen, la vuelvo a buscar")
            cap.release()
            cap = None
            continue
        ok, jpeg = cv2.imencode(".jpg", frame, params)
        if ok:
            msg = CompressedImage()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "webcam"
            msg.format = "jpeg"
            msg.data = jpeg.tobytes() if hasattr(jpeg, "tobytes") else jpeg.tostring()
            pub.publish(msg)
        rate.sleep()
    if cap is not None:
        cap.release()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
