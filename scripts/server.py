
# Servidor WebSocket que recebe frames JPEG do browser, extrai landmarks com MediaPipe, aplica normalização, classifica com GRU e devolve a predição em JSON.
# Uso: python scripts/server.py


import asyncio
import json
import numpy as np
import cv2
import joblib
from pathlib import Path
from collections import deque

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe import Image, ImageFormat

import websockets
import tensorflow as tf

#  configurações 
ROOT         = Path(__file__).parent.parent
CFG_PATH     = ROOT / "data"  / "classes.json"
MODEL_PATH   = ROOT / "model" / "lstm_model.keras"
ENCODER_PATH = ROOT / "model" / "label_encoder.pkl"
MP_MODEL     = ROOT / "data"  / "hand_landmarker.task"
NORM_MIN     = ROOT / "data"  / "splits" / "norm_min.npy"
NORM_MAX     = ROOT / "data"  / "splits" / "norm_max.npy"

HOST     = "localhost"
PORT     = 8765
MIN_CONF = 0.75

with open(CFG_PATH) as f:
    CFG = json.load(f)

N_FRAMES    = CFG["n_frames"]
N_LANDMARKS = CFG["n_landmarks"]
CLASSES     = CFG["classes"]

#  carrega normalização 
print("Carregando parâmetros de normalização...")
if NORM_MIN.exists() and NORM_MAX.exists():
    x_min    = np.load(str(NORM_MIN))
    x_max    = np.load(str(NORM_MAX))
    denom    = np.where(x_max - x_min == 0, 1, x_max - x_min)
    USE_NORM = True
    print("  Normalização carregada.")
else:
    USE_NORM = False
    print("  [AVISO] norm_min.npy / norm_max.npy não encontrados — rodando sem normalização.")

#  carrega modelo e encoder 
print("Carregando modelo LSTM...")
model = tf.keras.models.load_model(str(MODEL_PATH))
model.predict(np.zeros((1, N_FRAMES, N_LANDMARKS), dtype=np.float32), verbose=0)
print("Modelo carregado.")

le = None
if ENCODER_PATH.exists():
    le = joblib.load(ENCODER_PATH)

#  configura MediaPipe 
options = HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(MP_MODEL)),
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=mp_vision.RunningMode.IMAGE,
)
detector = mp_vision.HandLandmarker.create_from_options(options)
print("MediaPipe carregado.")


def normalize(seq: np.ndarray) -> np.ndarray:
    """Aplica a mesma normalização min-max usada no treino."""
    if not USE_NORM:
        return seq
    return (seq - x_min) / denom


#  handler de cada cliente 
async def handle(websocket):
    print(f"[+] Cliente conectado: {websocket.remote_address}")
    frame_queue = deque(maxlen=N_FRAMES)
    frame_count = 0

    async for message in websocket:
        frame_count += 1

        # decodifica JPEG
        try:
            jpg = np.frombuffer(message, dtype=np.uint8)
            bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"  [AVISO] Erro ao decodificar frame: {e}")
            continue

        # extrai landmarks
        mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)

        vec = np.zeros(N_LANDMARKS, dtype=np.float32)
        hands_detected = False

        if result.hand_landmarks and result.handedness:
            hands_detected = True
            for hand_lm, handedness in zip(result.hand_landmarks, result.handedness):
                label  = handedness[0].category_name
                offset = 0 if label == "Left" else 63
                for i, lm in enumerate(hand_lm):
                    idx = offset + i * 3
                    vec[idx]     = lm.x
                    vec[idx + 1] = lm.y
                    vec[idx + 2] = lm.z

        frame_queue.append(vec)

        if len(frame_queue) < N_FRAMES or not hands_detected:
            await websocket.send(json.dumps({
                "label":      None,
                "confidence": 0.0,
                "hands":      hands_detected,
            }))
            continue

        # normaliza e prediz
        seq      = normalize(np.array(frame_queue, dtype=np.float32))
        seq_in   = seq[np.newaxis]
        probs    = model.predict(seq_in, verbose=0)[0]
        idx      = int(np.argmax(probs))
        conf     = float(probs[idx])

        label = (le.classes_[idx] if le else CLASSES[idx]) if conf >= MIN_CONF else None

        await websocket.send(json.dumps({
            "label":      label,
            "confidence": round(conf, 3),
            "hands":      hands_detected,
        }))

    print(f"[-] Cliente desconectado após {frame_count} frames")


async def main():
    print(f"\nServidor WebSocket rodando em ws://{HOST}:{PORT}")
    print("Abra http://localhost:8080/web/ no browser")
    print("Pressione Ctrl+C para parar\n")
    async with websockets.serve(handle, HOST, PORT, max_size=2**20):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())