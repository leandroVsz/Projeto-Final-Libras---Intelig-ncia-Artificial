
# Converte lstm_model.keras para TF.js layers-model format.

# Uso: python scripts/convert_to_tfjs.py


import sys
import json
import numpy as np
from pathlib import Path

ROOT       = Path(__file__).parent.parent
MODEL_PATH = ROOT / "model" / "lstm_model.keras"
TFJS_DIR   = ROOT / "model" / "tfjs"
CFG_PATH   = ROOT / "data" / "classes.json"

if not MODEL_PATH.exists():
    print(f"[ERRO] Modelo não encontrado em: {MODEL_PATH}")
    sys.exit(1)

TFJS_DIR.mkdir(parents=True, exist_ok=True)

import tensorflow as tf

with open(CFG_PATH) as f:
    CFG = json.load(f)

N_FRAMES    = CFG["n_frames"]
N_LANDMARKS = CFG["n_landmarks"]
N_CLASSES   = CFG["n_classes"]

print(f"Carregando modelo: {MODEL_PATH}")
model = tf.keras.models.load_model(str(MODEL_PATH))

#  coleta pesos com nomes prefixados pelo nome da camada 
all_bytes    = bytearray()
weight_specs = []

for layer in model.layers:
    for wt in layer.weights:
        w = wt.numpy().astype(np.float32)
        b = w.tobytes()

        # pega só o sufixo do nome (kernel, recurrent_kernel, bias)
        raw_name = wt.name  # ex: "lstm_1/kernel" ou apenas "kernel"
        suffix   = raw_name.split("/")[-1]  # kernel | recurrent_kernel | bias

        # monta nome no formato que o TF.js espera: "layer_name/suffix"
        tfjs_name = f"{layer.name}/{suffix}"

        weight_specs.append({
            "name":  tfjs_name,
            "shape": list(w.shape),
            "dtype": "float32",
        })
        all_bytes.extend(b)
        print(f"  peso: {tfjs_name}  shape={list(w.shape)}")

bin_name = "group1-shard1of1.bin"
with open(TFJS_DIR / bin_name, "wb") as f:
    f.write(all_bytes)

#  monta topologia Functional 
def layer_to_tfjs(layer, inbound_names):
    cls  = layer.__class__.__name__
    cfg  = layer.get_config()
    name = layer.name
    inbound = [[n, 0, 0, {}] for n in inbound_names]

    if cls == "InputLayer":
        return {
            "class_name": "InputLayer",
            "name": name,
            "inbound_nodes": [],
            "config": {
                "batch_input_shape": [None, N_FRAMES, N_LANDMARKS],
                "dtype": "float32",
                "sparse": False,
                "ragged": False,
                "name": name,
            }
        }
    elif cls == "LSTM":
        return {
            "class_name": "LSTM",
            "name": name,
            "inbound_nodes": [inbound],
            "config": {
                "name": name,
                "trainable": True,
                "units": cfg["units"],
                "activation": cfg["activation"],
                "recurrent_activation": cfg["recurrent_activation"],
                "use_bias": cfg["use_bias"],
                "return_sequences": cfg["return_sequences"],
                "return_state": False,
                "go_backwards": False,
                "stateful": False,
                "unroll": False,
                "dropout": float(cfg["dropout"]),
                "recurrent_dropout": float(cfg["recurrent_dropout"]),
                "implementation": 2,
            }
        }
    elif cls == "Dropout":
        return {
            "class_name": "Dropout",
            "name": name,
            "inbound_nodes": [inbound],
            "config": {
                "name": name,
                "trainable": True,
                "rate": float(cfg["rate"]),
                "noise_shape": None,
                "seed": None,
            }
        }
    elif cls == "Dense":
        return {
            "class_name": "Dense",
            "name": name,
            "inbound_nodes": [inbound],
            "config": {
                "name": name,
                "trainable": True,
                "units": cfg["units"],
                "activation": cfg["activation"],
                "use_bias": cfg["use_bias"],
                "kernel_initializer": {"class_name": "GlorotUniform", "config": {}},
                "bias_initializer":   {"class_name": "Zeros", "config": {}},
            }
        }
    else:
        print(f"  [AVISO] Camada não mapeada: {cls}")
        return None

layer_nodes = []
prev_name   = None
for layer in model.layers:
    inbounds = [] if layer.__class__.__name__ == "InputLayer" else [prev_name]
    node = layer_to_tfjs(layer, inbounds)
    if node:
        layer_nodes.append(node)
    prev_name = layer.name

topology = {
    "class_name": "Functional",
    "config": {
        "name":          model.name,
        "trainable":     True,
        "input_layers":  [[model.layers[0].name, 0, 0]],
        "output_layers": [[model.layers[-1].name, 0, 0]],
        "layers":        layer_nodes,
    }
}

model_json = {
    "format":          "layers-model",
    "generatedBy":     f"TensorFlow {tf.__version__}",
    "convertedBy":     "custom convert_to_tfjs.py",
    "modelTopology":   topology,
    "weightsManifest": [
        {
            "paths":   [bin_name],
            "weights": weight_specs,
        }
    ],
}

with open(TFJS_DIR / "model.json", "w") as f:
    json.dump(model_json, f, indent=2)

print("\nArquivos gerados:")
for fp in sorted(TFJS_DIR.iterdir()):
    size_kb = fp.stat().st_size // 1024
    print(f"  {fp.name:40s}  {size_kb} KB")

print("\nConversão concluída.")