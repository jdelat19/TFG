# Robot que reacciona a las emociones humanas

Sistema en **ROS Noetic** que detecta en tiempo real los **gestos** y la **emoción** de una persona
(por la cara con la cámara y, opcionalmente, por la voz con el micrófono) y la usa de dos formas:

- **Avatar**: una ventana muestra una imagen o un vídeo según la emoción o el gesto, con las manos
  de la persona dibujadas en 3D.
- **TurtleBot2** (real o simulado en Gazebo): el robot reacciona a la emoción.

El robot se comporta como un **perro** (`dog_behaviors.py`):

| Emoción | El robot, como un perro... |
|---|---|
| Feliz | **saluda**: se acerca rápido y, al llegar, mueve la cola (giritos rápidos de ±15°) |
| Triste | **consuela**: se acerca despacio hasta quedarse muy cerca (0,5 m) y se queda quieto |
| Enojo / Disgusto | **rabo entre las patas**: retrocede un poco mirándote y **se esconde debajo** de una mesa o silla |
| Miedo | **se pone a tu lado**, como un perro cuando su dueño se asusta |
| Sorpresa | **curiosea**: ladea la cabeza a un lado y al otro y se acerca a olisquear a pasitos |
| Neutral | **te sigue** a ~1 m (se acerca o se aparta) |

Con la IA personalizada puede elegir además **jugar** (se contonea), **husmear** (da vueltas por
la zona sin alejarse) o **sentarse** (quieto mirándote).

De dónde sale cada reacción y qué estudios la respaldan: [docs/perro_referencias.md](docs/perro_referencias.md).

**Cómo lo hace:** MediaPipe Holistic saca los puntos del cuerpo, la cara y las manos; los gestos
salen de reglas geométricas sobre esos puntos y la emoción facial de HSEmotion (red entrenada con
AffectNet). La voz se transcribe con Whisper y su emoción combina el texto (RoBERTa), el tono
(wav2vec 2.0) y una lista de frases clave. El robot ve el entorno con un lidar o con la cámara de
profundidad (que imita un lidar de 63°) y reconoce las mesas por sus patas.

## 1. Requisitos

- PC con **Ubuntu 20.04** (obligatorio para ROS Noetic), webcam y, para la voz, micrófono.
- ~15 GB libres y conexión a internet durante la instalación.
- Solo para el robot real: un **TurtleBot2** (base Kobuki + cámara de profundidad) con su portátil
  y `turtlebot_bringup` instalado, en la misma red WiFi que el PC.

## 2. Instalación

```bash
sudo apt install -y git
git clone https://github.com/jdelat19/TFG.git ~/TFG
cd ~/TFG
./install.sh
```

`install.sh` lo hace todo (tarda entre 20 y 60 minutos y pide la contraseña de `sudo`): instala ROS
Noetic con Gazebo, crea un entorno de Python en `.venv` con las versiones exactas que se usaron en
el desarrollo, descarga los modelos de IA, compila el workspace, añade ROS a `~/.bashrc` y pasa los
tests. Al final pregunta la IP del TurtleBot2: **pulsa Enter si solo vas a usar la simulación**.

Si algo falla, vuelve a ejecutar `./install.sh`: retoma lo que falte. Al terminar, **abre una
terminal nueva**.

## 3. Uso

Todo se lanza desde un menú que se maneja con las flechas y Enter:

```bash
rosrun human_detection launch_menu.py
```

| Opción | Qué abre |
|---|---|
| **Avatar** → Cara + imágenes | Cámara y avatar con la imagen de la emoción facial |
| Avatar → Voz + cara + imágenes | Igual, y la voz manda si no es neutral (pide elegir micrófono) |
| Avatar → Voz + cara + vídeos | Igual, con vídeos en lugar de imágenes |
| Avatar → Cara + vídeos de gestos | Vídeo según el gesto (p. ej. rascarse el cuello) |
| **TurtleBot** → Simulación con cámara | Gazebo + tu webcam: el robot simulado reacciona a tu cara |
| TurtleBot → Simulación con emociones a elegir | Gazebo + un panel para mandar emociones a mano |
| TurtleBot → Robot real | El TurtleBot2 reacciona a la cara que ve su cámara |
| TurtleBot → Robot real con emociones a elegir | El TurtleBot2 obedece a un panel (incluye **parar**) |
| **IA personalizada** → Registrar persona | Toma 30 fotos de tu cara para que el robot te reconozca |
| IA personalizada → Simulación con IA y persona virtual | Gazebo + una persona virtual con gustos ocultos: se ve aprender sin cámara |
| IA personalizada → Simulación con IA y cámara | Gazebo + tu webcam: el robot aprende qué te anima a ti |
| IA personalizada → Robot real con IA | Igual con el TurtleBot2 real |
| IA personalizada → Robot real con IA y emociones a elegir | Eliges una persona registrada y, en un panel, cómo está: la IA mueve el TurtleBot2 real y aprende de cómo cambias la emoción. Se ve la cámara del robot (solo para mirar) con la emoción del robot y el mapa mental |
| IA personalizada → Ver lo que ha aprendido | Para cada emoción, cuánto espera que te ayude cada acción |
| IA personalizada → Borrar persona | Borra su cara y todo lo aprendido de ella |

Con el TurtleBot, la ventana de la cámara muestra también **la emoción del robot**: cómo se
siente el perro según lo que hace (contento al saludar, asustado al esconderse, cariñoso al
consolar, curioso, juguetón, protector...), qué está haciendo y a qué emoción reacciona.

En la simulación el menú pregunta el mundo (habitación con mesa, pasillo, varias mesas o habitación
vacía) y el sensor (lidar 360° o cámara de profundidad como el robot real). Con el TurtleBot se abre
además el **mapa mental**: lo que el robot cree que hay a su alrededor visto desde arriba.

Para cerrar: `Esc` en las ventanas de cámara y mapa, `Ctrl+C` en la terminal o **Salir** en el panel.

### IA personalizada

Con la tabla fija cada emoción tiene siempre la misma reacción. Con la IA el robot **aprende qué
acción mejora el ánimo de cada persona**: lo que anima a una no tiene por qué animar a otra.

1. **¿Quién es?** FaceNet convierte la cara en un vector de 512 números y una **SVM** (máquina de
   vectores de soporte) decide de quién es; si no se parece a nadie registrado es "invitado".
2. **¿Cómo está?** Las probabilidades de las 7 emociones se resumen en un **ánimo** de -1 a +1
   (feliz +1, neutral 0, triste -0,8, enojo -0,9...).
3. **¿Qué hace?** Elige uno de los 9 comportamientos de perro (saludar, consolar, esconderse,
   ponerse al lado, curiosear, seguir, jugar, husmear o sentarse) con **LinUCB**, un algoritmo de
   aprendizaje por refuerzo (bandido contextual) con un modelo lineal por acción y por persona:
   **el perro aprende qué le gusta a su dueño**.
4. **¿Ha funcionado?** Al terminar la acción mide cuánto ha cambiado su ánimo: esa es la
   recompensa con la que aprende. Lo aprendido se guarda en `~/.tfg_ia/` y se recuerda de un día
   para otro.

Aprende **con cualquier ánimo**: si estás mal, busca lo que te anima; si estás contento, **corrige
lo que te molesta y mantiene lo que te gusta**. Para no molestar a propósito, explora más cuanto
peor estás: con ánimo bajo prueba cosas nuevas; con ánimo alto apenas explora y se queda con lo que
funciona, salvo que tu ánimo baje.

**Con enojo prefiere esconderse debajo de la mesa**: al elegir, esconderse gana un extra
proporcional a la probabilidad de enojo (`ANGRY_HIDE_BIAS` en `personal_ai.py`). Mientras aprende
se esconde con enojo un 50 % más de veces que sin el extra, pero si a alguien le sienta mal de
verdad, lo aprendido acaba pesando más y deja de hacerlo.

Al principio se comporta como la tabla fija y se va separando según aprende. Con personas virtuales
(`ai_benchmark.py`, 100 episodios cada una, a veces mal y a veces contentas): elige la mejor acción
el 61 % de las veces frente al 10 % de la tabla fija, y estando contenta hace algo que le molesta
el 3 % de las veces frente al 20 %. A quien le molesta que le salude deja de saludarle (0 %):

![Aprendizaje de la IA](docs/ia_aprendizaje.png)

Las caras se guardan solo en este PC como vectores (no como fotos) y se borran desde el menú.

### Robot real

1. **Una sola vez**, en el portátil del robot (por SSH): añadir a su `~/.bashrc`
   ```bash
   export ROS_MASTER_URI=http://IP_DEL_ROBOT:11311
   export ROS_IP=IP_DEL_ROBOT
   ```
   y en el PC, si no lo hizo `install.sh`, añadir a `~/.bashrc`
   ```bash
   export ROS_MASTER_URI=http://IP_DEL_ROBOT:11311
   export ROS_HOSTNAME=IP_DEL_PC
   export ROS_IP=IP_DEL_PC
   ```
   (las IP salen con `hostname -I` en cada máquina). El master de ROS corre en el robot.
2. Encender la base Kobuki y el portátil del robot, y conectar los dos equipos a la misma red.
3. En el PC: `bash run.sh`. Pide usuario, IP y contraseña del portátil del robot, arranca por SSH la
   base, la cámara de profundidad y, si hay una webcam USB conectada al portátil del robot, también
   esa (`robot_webcam.py`, terminal 6). Comprueba que llegan `/odom`, `/scan` y la imagen, y abre
   Terminator con el menú (terminal 1) y los monitores de velocidad y odometría.
4. Colocar el robot **mirando a la persona, a ~1 m**, y elegir en el menú **TurtleBot → Robot real**
   (o **con emociones a elegir** para controlarlo a mano). Para ver a la persona se usa la **webcam USB
   del robot** si está y, si no, la cámara del TurtleBot; el robot se mueve siempre con la cámara de
   profundidad y la odometría de la base. Al terminar, cerrar Terminator.

Para esconderse hace falta una mesa o silla más alta que el robot (~45 cm), con patas separadas al
menos 45 cm y visibles a la altura de la cámara (~30 cm del suelo), con ~1,5 m libres delante.

### Problemas frecuentes

| Problema | Solución |
|---|---|
| `rosrun: command not found` o no encuentra `human_detection` | Abrir una terminal nueva (o `source ~/.bashrc`) |
| La ventana de la cámara sale negra | Otra aplicación usa la webcam; ciérrala. Comprobar con `v4l2-ctl --list-devices` |
| La voz no detecta nada | Elegir otro micrófono en el menú; ver la lista con `.venv/bin/python -m sounddevice` |
| `run.sh`: "Contraseña incorrecta" o "No se pudo conectar" | Comprobar IP y usuario con `ssh usuario@IP_DEL_ROBOT` |
| `run.sh`: "ROS_MASTER_URI es ... pero la IP del robot es ..." | Corregir la IP del robot en `~/.bashrc` del PC y abrir otra terminal |
| `run.sh`: "Sin odometría" | Base Kobuki apagada o cable USB suelto (mirar la terminal 5) |
| El robot no encuentra la mesa | Ver el mapa mental; con "emociones a elegir" cada vuelta se guarda en `~/.ros/tfg_vueltas/` |
| El robot se mueve sin querer | Panel → **parar** o `Ctrl+C` en la terminal 1 (si se corta la conexión, la base se para sola en ~0,6 s) |

## 4. Estructura

```
TFG/
├── install.sh                 Instalación completa
├── run.sh                     Arranque del TurtleBot2 real (SSH + Terminator + menú)
├── PRUEBAS_FUNCIONALES.md     Batería de 30 pruebas para verificar y grabar el sistema
├── requirements*.txt          Dependencias de Python (lock = versiones exactas)
├── docs/capturas/             Capturas de gestos y emociones detectados
├── docs/ia_aprendizaje.png    Curvas de aprendizaje de la IA personalizada
└── src/human_detection/       Paquete ROS (ver su README para el detalle técnico)
    ├── launch/                Avatar, TurtleBot y simulación en Gazebo
    ├── scripts/               Nodos: detección, voz, avatar, TurtleBot, mapa mental, IA y menú
    ├── src/                   Lógica: gestos, emociones, lidar, comportamientos e IA personalizada
    ├── config/                Frases clave de cada emoción para la voz
    ├── media/                 Imágenes y vídeos del avatar
    ├── urdf/, worlds/         Robot y mundos de la simulación
    └── test/                  Tests automáticos
```

Detalle de nodos, topics, algoritmos y parámetros: [src/human_detection/README.md](src/human_detection/README.md).

## 5. Pruebas

- **Tests automáticos** (sin cámara ni robot, unos segundos):
  `cd src/human_detection && ../../.venv/bin/python -m pytest test/`
- **Pruebas funcionales** con cámara, simulación y robot: [PRUEBAS_FUNCIONALES.md](PRUEBAS_FUNCIONALES.md).

## 6. Tecnologías

ROS Noetic, Gazebo 11, OpenCV, MediaPipe Holistic, HSEmotion (`enet_b2_7`, onnxruntime), FER
(alternativa), Whisper, RoBERTa (`cardiffnlp/twitter-roberta-base-emotion`), wav2vec 2.0
(`superb/wav2vec2-base-superb-er`), PyOpenGL y GLFW.
