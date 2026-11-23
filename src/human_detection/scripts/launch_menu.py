#!/usr/bin/env python3
"""Menú de terminal para lanzar todas las partes del proyecto.

Uso:  rosrun human_detection launch_menu.py   (run.sh lo abre en la terminal 1)

Se maneja con las flechas ↑/↓ y Enter (o pulsando el número de la opción).
Cada opción acaba llamando a roslaunch con los argumentos adecuados:

  Avatar (1-4)                       human_detection.launch mode:=N [use_voice:=true]
  Simulación con cámara              turtlebot_emotion.launch gazebo:=true
  Simulación con emociones a elegir  igual, sin cámara, y un panel que publica
                                     en /emotion_override
  Robot real                         turtlebot_emotion.launch con la cámara del robot
  Robot real con emociones a elegir  igual, con el panel (el robot obedece al panel)
  IA personalizada                   igual que las de arriba con decision:=ia, más
                                     registrar personas y ver lo aprendido
  Robot real con IA y emociones      decision:=ia sin cámara; el panel publica en
  a elegir                           /human_state la persona registrada elegida
                                     y su emoción, como haría la cámara

Las simulaciones siempre usan un roscore local (local_env) para no mover el
robot real por error si ROS_MASTER_URI apunta a él.
"""
import os
import select
import shutil
import signal
import subprocess
import sys
import termios
import time
import tty

DEFAULT_MICROPHONE = 14  # mismo valor por defecto que en los launch
SIM_LOG = os.path.expanduser("~/.ros/log/tfg_menu_turtlebot.log")
REAL_LOG = os.path.expanduser("~/.ros/log/tfg_menu_robot_real.log")
LOCAL_MASTER = "http://localhost:11311"

INTERACTIVE = sys.stdin.isatty() and sys.stdout.isatty()
USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def style(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(t): return style(t, "1")
def dim(t): return style(t, "2")
def cyan(t): return style(t, "36")
def green(t): return style(t, "32")
def yellow(t): return style(t, "33")
def red(t): return style(t, "31")
def highlight(t): return style(t, "1;30;46")


def clear():
    if USE_COLOR:
        print("\033[2J\033[H", end="")


def header(title, subtitle=""):
    width = 50
    print(cyan("╭" + "─" * width + "╮"))
    print(cyan("│") + bold(title.center(width)) + cyan("│"))
    if subtitle:
        print(cyan("│") + dim(subtitle.center(width)) + cyan("│"))
    print(cyan("╰" + "─" * width + "╯"))


# ---------------------------------------------------------------------------
# Selección con flechas (interfaz de terminal sin dependencias)
# ---------------------------------------------------------------------------
def read_key():
    """Lee una tecla sin esperar a Enter: 'up', 'down', 'enter', 'quit' o el carácter."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd, termios.TCSANOW)  # TCSANOW: no descartar teclas pendientes
        ch = os.read(fd, 1)
        if ch == b"\x1b":
            # Las flechas llegan como ESC [ A/B; un ESC solo es salir
            if not select.select([fd], [], [], 0.05)[0]:
                return "quit"
            return {b"[A": "up", b"[B": "down"}.get(os.read(fd, 2))
        if ch == b"\x03":
            raise KeyboardInterrupt
        if ch in (b"\r", b"\n"):
            return "enter"
        return ch.decode(errors="ignore").lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def section(title):
    return ("section", title, "", None)


def option(label, hint="", value=None):
    return ("option", label, hint, value)


def choose(title, subtitle, entries, selected=None, footer="", numbers=True):
    """Muestra una lista y devuelve el `value` de la opción elegida (None si se sale).

    `selected` es el value que aparece marcado al principio. Con `numbers`,
    las opciones se pueden elegir también pulsando su número.
    """
    opts = [i for i, e in enumerate(entries) if e[0] == "option"]
    values = [entries[i][3] for i in opts]
    pos = values.index(selected) if selected is not None and selected in values else 0

    if not INTERACTIVE:
        return _choose_typed(entries, opts)

    print("\033[?25l", end="")  # ocultar cursor
    try:
        while True:
            clear()
            header(title, subtitle)
            n = 0
            for i, (kind, label, hint, _) in enumerate(entries):
                if kind == "section":
                    print("\n  " + bold(label) if label else "")
                    continue
                n += 1
                key = f"{n}" if numbers and n <= 9 else " "
                if i == opts[pos]:
                    print(f"  {cyan('›')} {highlight(f' {key}  {label} ')}  {dim(hint)}")
                else:
                    print(f"    {cyan(key)}  {label}  {dim(hint)}")
            if footer:
                print("\n" + footer)
            print(dim("\n  ↑/↓ moverse · Enter elegir · q salir"))

            key = read_key()
            if key in ("up", "k"):
                pos = (pos - 1) % len(opts)
            elif key in ("down", "j"):
                pos = (pos + 1) % len(opts)
            elif key == "enter":
                return values[pos]
            elif key in ("quit", "q"):
                return None
            elif numbers and key and key.isdigit() and 1 <= int(key) <= min(len(opts), 9):
                return values[int(key) - 1]
    finally:
        print("\033[?25h", end="", flush=True)  # mostrar cursor


def _choose_typed(entries, opts):
    """Alternativa sin flechas cuando no hay terminal (p. ej. con una tubería)."""
    for n, i in enumerate(opts, 1):
        print(f"  {n}  {entries[i][1]}")
    try:
        choice = input("  › ").strip()
    except EOFError:
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(opts):
        return entries[opts[int(choice) - 1]][3]
    return None


def pause(message):
    print(message)
    print(dim("\n  Pulsa una tecla para volver al menú"))
    if INTERACTIVE:
        read_key()


def local_env():
    """Entorno con el roscore de este PC.

    La simulación nunca debe ir al master del robot real (si ROS_MASTER_URI
    apunta a él, Gazebo publicaría /odom y /scan falsos y movería el robot).
    """
    env = dict(os.environ, ROS_MASTER_URI=LOCAL_MASTER, ROS_HOSTNAME="localhost")
    env.pop("ROS_IP", None)
    return env


def roslaunch(*args, env=None):
    """Lanza roslaunch en primer plano; Ctrl+C lo para y vuelve al menú."""
    cmd = ["roslaunch", "human_detection", *args]
    clear()
    print(dim("  $ " + " ".join(cmd)) + "\n")
    proc = subprocess.Popen(cmd, env=env)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.wait()


# ---------------------------------------------------------------------------
# Micrófono
# ---------------------------------------------------------------------------
CANCEL = "cancel"


def choose_microphone():
    """Devuelve el índice del micrófono elegido, o CANCEL."""
    try:
        import sounddevice as sd
        devices = [(i, d["name"]) for i, d in enumerate(sd.query_devices())
                   if d["max_input_channels"] > 0]
    except Exception as e:
        pause(yellow(f"\n  No se pudieron listar los micrófonos ({e}). Se usará el {DEFAULT_MICROPHONE}."))
        return DEFAULT_MICROPHONE

    entries = [option(f"{idx:>3}  {name}", "por defecto" if idx == DEFAULT_MICROPHONE else "", idx)
               for idx, name in devices]
    mic = choose("Micrófono", "¿Qué micrófono usar para la voz?", entries,
                 selected=DEFAULT_MICROPHONE, numbers=False)
    return CANCEL if mic is None else mic


# ---------------------------------------------------------------------------
# Acciones de cada opción del menú
# ---------------------------------------------------------------------------
def run_avatar(mode, voice):
    args = ["human_detection.launch", f"mode:={mode}", f"use_voice:={str(voice).lower()}"]
    if voice:
        mic = choose_microphone()
        if mic == CANCEL:
            return
        args.append(f"microphone:={mic}")
    roslaunch(*args)


def master_online(uri):
    import rosgraph
    return rosgraph.is_master_online(master_uri=uri)


def ros_already_running():
    """Si ya hay un roscore local, pregunta si seguir (evita abrir un segundo Gazebo)."""
    if not master_online(LOCAL_MASTER):
        return False
    go_on = choose("Ya hay un ROS en marcha", LOCAL_MASTER, [
        option("Volver", "ciérralo primero (Ctrl+C en su terminal)", False),
        option("Continuar igualmente", "puede abrir un segundo Gazebo", True),
    ], footer=yellow("  Si ya tienes Gazebo abierto, este se sumaría al que hay."))
    return not go_on


WORLDS = [
    ("emotion_room", "Habitación con mesa", "una mesa a la vista"),
    ("emotion_far_table", "Pasillo con mesa al fondo", "la encuentra en la tercera búsqueda"),
    ("emotion_furniture", "Mesas, sillas y mesa baja", "se atasca en la baja y busca otra"),
    ("emotion_empty", "Habitación vacía", "no hay mesa: huye 3 veces y se para"),
]


def choose_world():
    """Devuelve los argumentos de mundo y sensor de la simulación, o CANCEL."""
    entries = [option(label, hint, name) for name, label, hint in WORLDS]
    world = choose("Mundo de Gazebo", "¿Dónde se prueba el robot?", entries)
    if world is None:
        return CANCEL
    sensor = choose("Sensor del robot simulado", "¿Qué lleva el TurtleBot?", [
        option("Lidar 360º", "odometría perfecta", "lidar"),
        option("Cámara de profundidad", "como el robot real: 63º, nada a menos de 0.45 m "
               "y odometría con deriva", "camera"),
    ])
    if sensor is None:
        return CANCEL
    odom = "encoder" if sensor == "camera" else "world"
    return [f"world:={world}", f"sim_sensor:={sensor}", f"sim_odom:={odom}"]


def run_turtlebot_sim_camera(*extra):
    world = choose_world()
    if world == CANCEL or ros_already_running():
        return
    roslaunch("turtlebot_emotion.launch", "gazebo:=true", "use_camera:=true", "map:=true", *world,
              *extra, env=local_env())


def run_turtlebot_real(*extra):
    master = os.environ.get("ROS_MASTER_URI", "")
    lines = [f"  ROS_MASTER_URI = {cyan(master or '(sin definir)')}"]
    if not master or "localhost" in master:
        lines.append(yellow("  Apunta a este PC: lanza en el portátil del TurtleBot2"))
        lines.append(dim("    roslaunch turtlebot_bringup minimal.launch  (y el driver del lidar)"))
        lines.append(dim("    roslaunch turtlebot_bringup 3dsensor.launch  (cámara del robot)"))
    lines.append(camera_line(master))
    lines.append(dim("  Coloca el robot mirando hacia ti, a ~1 m."))

    confirm = choose("TurtleBot real", "¿Lanzar?", [
        option("Sí, lanzar", value=True),
        option("No, volver", value=False),
    ], selected=False, footer="\n".join(lines))
    if not confirm:
        return
    roslaunch("turtlebot_emotion.launch", "use_camera:=true", "map:=true",
              *camera_launch_args(person_camera(master)), *extra)


EMOTIONS = [
    ("parar", "se para del todo (hasta mandar otra emoción)"),
    ("feliz", "saluda: viene y mueve la cola"),
    ("triste", "consuela: se acerca despacio y se queda cerca"),
    ("enojo", "rabo entre las patas: retrocede y se esconde"),
    ("miedo", "se pone a tu lado"),
    ("sorpresa", "curiosea: ladea la cabeza y olisquea"),
    ("neutral", "te sigue a ~1 m"),
]


def stop_group(proc, name):
    """Para con Ctrl+C un proceso lanzado con start_new_session y sus hijos."""
    if proc is None or proc.poll() is not None:
        return
    print(dim(f"\n  Cerrando {name}..."))
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


# Publicador de /emotion_override en un proceso aparte: así cada panel usa el
# master que toca (local o el del robot) y no hace falta rospy.init_node en el menú
SENDER = r"""
import sys, rospy
from std_msgs.msg import String
rospy.init_node("emotion_panel", anonymous=True, disable_signals=True)
pub = rospy.Publisher("/emotion_override", String, queue_size=1, latch=True)
for line in sys.stdin:
    pub.publish(String(data=line.strip()))
rospy.sleep(0.5)  # que llegue el último mensaje antes de salir
"""


# Panel de la IA: hace de cámara. Publica a 10 Hz en /human_state la emoción
# elegida para la persona registrada, y la IA elige qué hace el robot y aprende
# de cómo cambia. "parar" deja de publicar y para el robot (/emotion_override);
# la siguiente emoción lo reanuda con "auto" (que no se salta la IA).
HUMAN_SENDER = r"""
import json, sys, threading, rospy
from std_msgs.msg import String
name, emotions = sys.argv[1], sys.argv[2].split(",")
rospy.init_node("ai_emotion_panel", anonymous=True, disable_signals=True)
human = rospy.Publisher("/human_state", String, queue_size=10)
override = rospy.Publisher("/emotion_override", String, queue_size=1, latch=True)
state = {"emotion": None, "done": False}

def read_panel():
    for line in sys.stdin:
        label = line.strip()
        if label == "parar":
            state["emotion"] = None
            override.publish(String(data="parar"))
        elif label in emotions:
            if state["emotion"] is None:
                override.publish(String(data="auto"))
            state["emotion"] = label
    state["done"] = True

threading.Thread(target=read_panel, daemon=True).start()
rate = rospy.Rate(10)
while not state["done"]:
    e = state["emotion"]
    if e:
        rest = 0.1 / (len(emotions) - 1)
        probs = {x: 0.9 if x == e else rest for x in emotions}
        human.publish(String(data=json.dumps({
            "emotion": e.capitalize(), "confidence": 0.9, "probabilities": probs,
            "person": name, "gesture": "Ninguno"})))
    rate.sleep()
rospy.sleep(0.5)  # que llegue el último "parar" antes de salir
"""


class EmotionSender:
    def __init__(self, env, log, script=SENDER, args=()):
        self.proc = subprocess.Popen([sys.executable, "-c", script, *args], stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT, env=env,
                                     text=True, start_new_session=True)

    def send(self, label):
        if self.proc.poll() is None:
            self.proc.stdin.write(label + "\n")
            self.proc.stdin.flush()

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def run_turtlebot_sim_manual():
    """Gazebo en segundo plano y un panel para mandar emociones.

    La cámara solo se abre si se elige "cámara" en el panel.
    """
    world = choose_world()
    if world == CANCEL or ros_already_running():
        return
    env = local_env()
    run_emotion_panel(
        ["gazebo:=true", "use_camera:=false", "map:=true", *world], env, SIM_LOG,
        camera_cmd=["rosrun", "human_detection", "human_detector_node.py"],
        title="Emociones para el TurtleBot", subtitle="Gazebo en marcha",
        starting="Arrancando Gazebo...", name="Gazebo")


def run_turtlebot_real_manual():
    """Robot real con un panel para mandar las emociones a mano.

    La cámara del robot se ve siempre (con el esqueleto y la emoción detectada),
    pero el robot solo obedece a las emociones del panel. También se abre el
    mapa mental.
    """
    master = confirm_real_robot("TurtleBot real · emociones a mano")
    if master is None:
        return
    run_emotion_panel(
        ["use_camera:=true", *camera_launch_args(person_camera(master)), "map:=true",
         "debug_dir:=" + os.path.expanduser("~/.ros/tfg_vueltas")],
        dict(os.environ), REAL_LOG, camera_cmd=None,
        title="Emociones para el TurtleBot real", subtitle=master,
        starting="Arrancando el nodo del robot...", name="el nodo del robot",
        initial="parar")


def confirm_real_robot(title):
    """Comprueba el robot real y pide confirmación. Devuelve ROS_MASTER_URI o None."""
    master = os.environ.get("ROS_MASTER_URI", "")
    clear()
    print(dim(f"\n  Comprobando el robot en {master or '(ROS_MASTER_URI sin definir)'}..."))
    problems = check_real_robot(master)
    lines = [f"  ROS_MASTER_URI = {cyan(master or '(sin definir)')}"]
    lines += [red("  ✗ " + p) for p in problems] or [green("  ✓ Llegan /scan y /odom del robot")]
    if not problems:
        lines.append(camera_line(master))
    lines += [dim("  Coloca el robot mirando hacia ti, a ~1 m, y deja sitio alrededor."),
              dim("  Ten a mano el botón \"parar\" (o Ctrl+C) por si acaso.")]
    entries = [option("Sí, lanzar", value=True), option("No, volver", value=False)]
    confirm = choose(title, "¿Lanzar?", entries,
                     selected=False if problems else True, footer="\n".join(lines))
    return master if confirm else None


RGB_TOPIC = "/camera/rgb/image_raw"


def robot_topics(master):
    import rosgraph
    try:
        return dict(rosgraph.Master("/launch_menu", master_uri=master).getPublishedTopics(""))
    except Exception:
        return {}


def robot_image_topic(master):
    """Imagen de la cámara del robot: la comprimida si existe (mucho menos WiFi)."""
    topics = robot_topics(master)
    if RGB_TOPIC + "/compressed" in topics:
        return RGB_TOPIC + "/compressed"
    return RGB_TOPIC


WEBCAM_TOPIC = "/webcam/image_raw/compressed"   # robot_webcam.py, en el portátil del robot


def person_camera(master):
    """Topic de la cámara con la que se ve a la persona en los modos del robot real.

    La webcam USB del robot (robot_webcam.py, la arranca run.sh) si se está
    publicando; si no, la parte RGB de la cámara de profundidad del TurtleBot.
    El robot se mueve siempre con la cámara de profundidad (/scan) y la
    odometría de la base, sea cual sea esta cámara.
    """
    if WEBCAM_TOPIC in robot_topics(master):
        return WEBCAM_TOPIC
    return robot_image_topic(master)


def camera_line(master):
    """Línea para la confirmación: con qué cámara se ve a la persona."""
    if person_camera(master) == WEBCAM_TOPIC:
        return green("  ✓ Te ve la webcam USB del robot; se mueve con su cámara de profundidad")
    return yellow("  ! Sin webcam USB: te ve la cámara del TurtleBot (mira la terminal 6)")


def camera_launch_args(topic):
    """Argumento de turtlebot_emotion.launch para la cámara de la persona."""
    return [f"image_topic:={topic}"]


def check_real_robot(master):
    """Lista de problemas que impiden probar con el robot real (vacía si todo bien)."""
    if not master or "localhost" in master or "127.0.0.1" in master:
        return ["ROS_MASTER_URI apunta a este PC, no al robot"]
    if not master_online(master):
        return ["No hay roscore en " + master + " (¿minimal.launch en el robot?)"]
    topics = robot_topics(master)
    if not topics:
        return ["No se pueden leer los topics del robot"]
    missing = [t for t in ("/scan", "/odom") if t not in topics]
    problems = [f"No se publica {t}" for t in missing]
    if "/scan" in missing:
        problems.append("Lanza en el robot: roslaunch turtlebot_bringup 3dsensor.launch")
    return problems


def run_emotion_panel(launch_args, env, log_path, camera_cmd, title, subtitle, starting, name,
                      initial=None, emotions=EMOTIONS, sender_args=None, camera_auto=False):
    """Lanza turtlebot_emotion.launch en segundo plano y abre el panel de emociones.

    Con `camera_cmd` el panel tiene la opción "cámara" para abrirla y usar su
    emoción; sin él, no. Con `camera_auto` la cámara se abre al arrancar y
    solo se mira (no hay opción "cámara"). `initial` se manda nada más arrancar. `emotions` son
    las opciones del panel. Con `sender_args` (nombre de la persona) el panel
    hace de cámara para la IA (HUMAN_SENDER) en lugar de forzar la emoción.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "w")
    proc = subprocess.Popen(
        ["roslaunch", "human_detection", "turtlebot_emotion.launch", *launch_args],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    camera = {"proc": None}
    sender = None

    def start_camera():
        if camera["proc"] is None or camera["proc"].poll() is not None:
            camera["proc"] = subprocess.Popen(camera_cmd, stdout=log, stderr=subprocess.STDOUT,
                                              start_new_session=True, env=env)

    try:
        clear()
        print(dim("\n  " + starting), end="", flush=True)
        while not master_online(env["ROS_MASTER_URI"]):
            if proc.poll() is not None:
                pause(red(f"\n  roslaunch ha terminado. Mira el log: {log_path}"))
                return
            time.sleep(0.5)
        if sender_args is None:
            sender = EmotionSender(env, log)
        else:
            sender = EmotionSender(env, log, HUMAN_SENDER, sender_args)
        if initial:
            sender.send(initial)
        if camera_auto:
            start_camera()
        emotion_panel(sender, proc, start_camera if camera_cmd and not camera_auto else None,
                      lambda: camera["proc"], title, subtitle, log_path, initial, emotions)
        if proc.poll() not in (None, 0):
            pause(red(f"\n  roslaunch ha terminado con error. Mira el log: {log_path}"))
    except KeyboardInterrupt:
        pass
    finally:
        clear()
        if sender is not None:
            sender.send("parar")
            sender.close()
        stop_group(camera["proc"], "la cámara")
        stop_group(proc, name)
        log.close()


def emotion_panel(sender, proc, start_camera, camera_proc, title, subtitle, log_path,
                  last=None, emotions=EMOTIONS):
    """Panel de emociones. Sin `start_camera` no se ofrece la opción "cámara"."""
    entries = [option(name, action, name) for name, action in emotions]
    entries.append(section(""))
    if start_camera is not None:
        entries.append(option("cámara", "abre la cámara y usa la emoción detectada", "auto"))
    entries.append(option("Salir", "para el robot y cierra todo", None))
    time.sleep(1.0)  # dar tiempo a que roslaunch falle si algo va mal
    while proc.poll() is None:
        cam = camera_proc()
        if last == "auto":
            footer = green("  ● Usando la emoción de la cámara")
        elif last == "parar":
            footer = yellow("  ■ Parado")
        elif last:
            footer = green(f"  ● Enviado: {last}")
        else:
            footer = dim("  Todavía no se ha enviado ninguna emoción")
        if cam is not None and cam.poll() is not None:
            footer += red("\n  La cámara se ha cerrado (mira el log)")
        elif cam is not None:
            footer += dim("\n  Cámara abierta (se cierra al salir)")
        footer += dim(f"\n  Log de ROS: {log_path}")

        value = choose(title, subtitle, entries, selected=last or "feliz", footer=footer)
        if value is None:
            return
        if value == "auto":
            start_camera()
        sender.send(value)
        last = value


# ---------------------------------------------------------------------------
# IA personalizada
# ---------------------------------------------------------------------------
sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "src"))
AI = ["decision:=ia"]


def run_ai_sim_virtual():
    world = choose_world()
    if world == CANCEL or ros_already_running():
        return
    roslaunch("turtlebot_emotion.launch", "gazebo:=true", "use_camera:=false",
              "virtual_person:=true", "map:=true", *AI, *world, env=local_env())


def run_ai_real_manual():
    """Robot real con IA: el panel dice cómo está una persona registrada.

    Sin cámara: el panel publica /human_state con esa persona y la emoción
    elegida, la IA decide qué hace el robot y aprende de cómo cambias la
    emoción después (se guarda en el perfil de esa persona).
    """
    from emotions import EMOTIONS as ALL_EMOTIONS
    name = choose_profile("Robot real con IA · emociones a elegir")
    if name is None:
        return
    master = confirm_real_robot(f"TurtleBot real · IA para {name}")
    if master is None:
        return
    topic = person_camera(master)
    emotions = [("parar", "se para del todo (hasta elegir otra emoción)")]
    emotions += [(e, f"{name} está {e}") for e in ALL_EMOTIONS]
    # La cámara del robot se ve (con la emoción que detecta) pero publica en otro
    # topic: quien manda es el panel
    camera = ["rosrun", "human_detection", "human_detector_node.py",
              f"_image_topic:={topic}", "_state_topic:=/human_state_camera"]
    run_emotion_panel(
        ["use_camera:=false", "map:=true", *AI,
         "debug_dir:=" + os.path.expanduser("~/.ros/tfg_vueltas")],
        dict(os.environ), REAL_LOG, camera_cmd=camera, camera_auto=True,
        title=f"¿Cómo está {name}?", subtitle="La IA elige qué hace el robot real",
        starting="Arrancando el nodo del robot y la IA...", name="el nodo del robot",
        initial="parar", emotions=emotions, sender_args=[name, ",".join(ALL_EMOTIONS)])


def register_person():
    from face_id import FaceRecognizer
    clear()
    header("Registrar persona", "Se toman 30 fotos de la cara con la webcam")
    people = FaceRecognizer().people
    print(dim(f"\n  Registradas: {', '.join(people) if people else 'nadie'}"))
    print(dim("  Los vectores de la cara se guardan solo en este PC (~/.tfg_ia)."))
    try:
        name = input("\n  Nombre (Enter para volver): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not name:
        return
    script = os.path.join(os.path.dirname(os.path.realpath(__file__)), "register_person.py")
    result = subprocess.run([sys.executable, script, name])
    pause(green("\n  Registro terminado") if result.returncode == 0 else yellow("\n  No se ha registrado"))


def choose_profile(title):
    from face_id import FaceRecognizer
    from personal_ai import list_profiles
    names = sorted(set(list_profiles()) | set(FaceRecognizer().people))
    if not names:
        pause(yellow("\n  Todavía no hay nadie registrado ni ningún perfil aprendido"))
        return None
    return choose(title, "¿De quién?", [option(n, value=n) for n in names])


def show_learned():
    from emotions import BEHAVIORS
    from personal_ai import ACTION_NAMES, Profile
    from user_simulator import NEGATIVE
    name = choose_profile("Lo que ha aprendido")
    if name is None:
        return
    profile = Profile.load(name)
    table, tried = profile.learned_table()
    clear()
    header(f"Lo que ha aprendido de {name}", f"{len(profile.history)} episodios")
    actions = profile.model.actions
    print("\n  " + bold(f"{'':10s}") + "".join(f"{ACTION_NAMES[a][:10]:>11s}" for a in actions))
    for e in NEGATIVE + ("sorpresa", "neutral"):
        row = table[e]
        best = max(row, key=row.get)
        cells = []
        for a in actions:
            text = f"{row[a]:+.2f}" + (f"({tried.get((e, a), 0)})" if tried.get((e, a)) else "   ")
            cells.append(green(f"{text:>11s}") if a == best else f"{text:>11s}")
        print(f"  {e:10s}" + "".join(cells))
    print(dim("\n  Mejora del ánimo que espera de cada acción (entre paréntesis, veces probada)."))
    print(dim("  En verde, la que elegiría. Sin experiencia sigue la tabla fija:"))
    print(dim("  " + ", ".join(f"{e} → {ACTION_NAMES[BEHAVIORS[e]]}" for e in NEGATIVE)))
    for ep in profile.history[-5:]:
        print(f"    {ep['emotion']:9s} + {ACTION_NAMES[ep['action']]:15s} "
              f"ánimo {ep['v0']:+.2f} → {ep['v1']:+.2f}  ({ep['reward']:+.2f})")
    pause("")


def delete_person():
    from face_id import FaceRecognizer
    from personal_ai import Profile
    name = choose_profile("Borrar persona")
    if name is None:
        return
    sure = choose(f"¿Borrar a {name}?", "Su cara y todo lo aprendido de ella", [
        option("No, volver", value=False), option("Sí, borrar", value=True)])
    if sure:
        FaceRecognizer().delete(name)
        if os.path.isfile(Profile.path(name)):
            os.remove(Profile.path(name))
        pause(green(f"\n  Borrado {name}"))


# ---------------------------------------------------------------------------
# Menú principal
# ---------------------------------------------------------------------------
MENU = [
    section("Avatar"),
    option("Cara + imágenes", value=lambda: run_avatar(1, voice=False)),
    option("Voz + cara + imágenes", value=lambda: run_avatar(2, voice=True)),
    option("Voz + cara + vídeos", value=lambda: run_avatar(3, voice=True)),
    option("Cara + vídeos de gestos", value=lambda: run_avatar(4, voice=False)),
    section("TurtleBot"),
    option("Simulación con cámara", value=run_turtlebot_sim_camera),
    option("Simulación con emociones a elegir", value=run_turtlebot_sim_manual),
    option("Robot real", value=run_turtlebot_real),
    option("Robot real con emociones a elegir", value=run_turtlebot_real_manual),
    section("IA personalizada"),
    option("Registrar persona", "foto de la cara para reconocerla", register_person),
    option("Simulación con IA y persona virtual", "ver cómo aprende, sin cámara",
           run_ai_sim_virtual),
    option("Simulación con IA y cámara", "aprende contigo", lambda: run_turtlebot_sim_camera(*AI)),
    option("Robot real con IA", value=lambda: run_turtlebot_real(*AI)),
    option("Robot real con IA y emociones a elegir", "eliges cómo está la persona registrada",
           run_ai_real_manual),
    option("Ver lo que ha aprendido", value=show_learned),
    option("Borrar persona", "su cara y lo aprendido", delete_person),
    section(""),
    option("Salir", value=None),
]


def main():
    if not shutil.which("roslaunch"):
        print(red("No se encuentra roslaunch. Carga el entorno primero:"))
        print("  source /opt/ros/noetic/setup.bash && source <carpeta del proyecto>/devel/setup.bash")
        print("  (install.sh lo añade a ~/.bashrc: abre una terminal nueva)")
        sys.exit(1)

    last = None
    while True:
        try:
            action = choose("TFG · Gestos y emociones",
                            "ROS " + os.environ.get("ROS_DISTRO", ""), MENU, selected=last)
        except KeyboardInterrupt:
            action = None
        if action is None:
            clear()
            return
        last = action
        action()


if __name__ == "__main__":
    main()
