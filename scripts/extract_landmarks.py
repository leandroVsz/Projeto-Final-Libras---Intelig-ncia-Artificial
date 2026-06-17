
# Lê os vídeos do MINDS-Libras diretamente de data/raw_videos/, detecta a classe pelo prefixo numérico do arquivo e salva arrays NumPy em data/landmarks/<classe>.npy

"""
Nomenclatura suportada (padrão MINDS-Libras):
  01AcontecrSinalizador01-1.mp4  → acontecer
  02AlunoSinalizador01-1.mp4     → aluno
  07BancoSinalizador08-2.mp4     → banco

Formato de saída:
  shape (N_amostras, N_FRAMES, N_LANDMARKS)
  N_FRAMES    = 45  (padded/truncated)
  N_LANDMARKS = 126 (21 pontos * 3 coords por mão, 2 mãos)
"""

import cv2
import numpy as np
import json
import re
from pathlib import Path
from tqdm import tqdm

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe import Image, ImageFormat

#  configurações 
ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data"
RAW_DIR   = DATA_DIR / "raw_videos"
LAND_DIR  = DATA_DIR / "landmarks"
CFG_PATH  = DATA_DIR / "classes.json"

with open(CFG_PATH) as f:
    CFG = json.load(f)

N_FRAMES    = CFG["n_frames"]      # 45
N_LANDMARKS = CFG["n_landmarks"]   # 126
CLASSES     = CFG["classes"]

LAND_DIR.mkdir(parents=True, exist_ok=True)

#  mapeamentos de detecção 
PREFIX_MAP = {
    "01": "acontecer",
    "02": "aluno",
    "03": "amarelo",
    "04": "america",
    "05": "aproveitar",
    "06": "bala",
    "07": "banco",
    "08": "banheiro",
    "09": "barulho",
    "10": "cinco",
    "11": "conhecer",
    "12": "espelho",
    "13": "esquina",
    "14": "filho",
    "15": "maca",
    "16": "medo",
    "17": "ruim",
    "18": "sapo",
    "19": "vacina",
    "20": "vontade",
}
NAME_MAP = {cls.capitalize(): cls for cls in CLASSES}

#  caminho do modelo MediaPipe 
# baixa o modelo hand_landmarker.task se não existir
import urllib.request
MODEL_PATH = DATA_DIR / "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if not MODEL_PATH.exists():
    print(f"Baixando modelo MediaPipe em {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download concluído.")


def detect_class_from_filename(filename: str) -> str | None:
    match = re.match(r'^(\d{2})', filename)
    if match and match.group(1) in PREFIX_MAP:
        return PREFIX_MAP[match.group(1)]
    for cap, cls in NAME_MAP.items():
        if cap in filename:
            return cls
    return None


def extract_landmarks_from_video(video_path: Path, detector) -> np.ndarray | None:
    """
    Processa um único vídeo frame a frame e retorna array (N_FRAMES, N_LANDMARKS).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [AVISO] Não foi possível abrir: {video_path.name}")
        return None

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)

        vec = np.zeros(N_LANDMARKS, dtype=np.float32)

        if result.hand_landmarks and result.handedness:
            for hand_lm, handedness in zip(result.hand_landmarks, result.handedness):
                label  = handedness[0].category_name  # "Left" ou "Right"
                offset = 0 if label == "Left" else 63
                for i, lm in enumerate(hand_lm):
                    idx = offset + i * 3
                    vec[idx]     = lm.x
                    vec[idx + 1] = lm.y
                    vec[idx + 2] = lm.z

        frames.append(vec)

    cap.release()

    if not frames:
        return None

    seq = np.array(frames, dtype=np.float32)
    T   = seq.shape[0]
    if T >= N_FRAMES:
        seq = seq[:N_FRAMES]
    else:
        pad = np.zeros((N_FRAMES - T, N_LANDMARKS), dtype=np.float32)
        seq = np.vstack([seq, pad])

    return seq  # (45, 126)


def main():
    # coleta todos os vídeos
    all_videos = sorted(set(
        list(RAW_DIR.glob("*.mp4")) + list(RAW_DIR.glob("*.avi")) +
        list(RAW_DIR.rglob("*.mp4")) + list(RAW_DIR.rglob("*.avi"))
    ))

    if not all_videos:
        print(f"[ERRO] Nenhum vídeo encontrado em: {RAW_DIR}")
        return

    print(f"Iniciando extração de landmarks")
    print(f"  Vídeos encontrados : {len(all_videos)}")
    print(f"  Classes esperadas  : {CLASSES}")
    print()

    # agrupa por classe
    buckets: dict[str, list[Path]] = {cls: [] for cls in CLASSES}
    ignorados = []
    for vf in all_videos:
        cls = detect_class_from_filename(vf.name)
        if cls:
            buckets[cls].append(vf)
        else:
            ignorados.append(vf.name)

    if ignorados:
        print(f"[AVISO] {len(ignorados)} vídeo(s) ignorado(s):")
        for nome in ignorados[:10]:
            print(f"  {nome}")
        print()

    # configura detector (modo imagem estática para processar frame a frame)
    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=mp_vision.RunningMode.IMAGE,
    )

    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for cls in CLASSES:
            videos = buckets[cls]
            print(f"Classe '{cls}': {len(videos)} vídeo(s)")

            if not videos:
                print(f"  [AVISO] Nenhum vídeo para '{cls}'")
                continue

            samples = []
            for vf in tqdm(videos, desc=f"  {cls}", leave=False):
                seq = extract_landmarks_from_video(vf, detector)
                if seq is not None:
                    samples.append(seq)

            if not samples:
                print(f"  [ERRO] Nenhuma amostra válida para '{cls}'")
                continue

            arr      = np.stack(samples)
            out_path = LAND_DIR / f"{cls}.npy"
            np.save(out_path, arr)
            print(f"  Salvo: {out_path.name}  shape={arr.shape}")

    print("\nExtração concluída.")
    print(f"Arquivos em: {LAND_DIR}")


if __name__ == "__main__":
    main()