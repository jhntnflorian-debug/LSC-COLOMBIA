"""
Verificacion rapida del modelo entrenado.

Carga el modelo y lo prueba sobre N muestras aleatorias del dataset.
Util para confirmar que el modelo aprendio despues del entrenamiento.

Uso:
    python -m src.verificar_modelo
    python -m src.verificar_modelo --n 20
"""

import argparse
import glob
import json
import os
import re
import numpy as np
import torch

from config import DATASETS_DIR, DEVICE, MODELOS_DIR, SEQUENCE_LENGTH
from src.contextos import CONTEXTO_DEFAULT
from src.modelo_secuencial import crear_modelo_secuencial

_PER_RE = re.compile(r"(Per\d+)", re.IGNORECASE)


def _pad(data, target):
    if len(data) >= target:
        return data[:target]
    pad = np.repeat(data[-1:], target - len(data), axis=0)
    return np.vstack([data, pad])


def main(n=10, contexto=CONTEXTO_DEFAULT):
    clases_path = os.path.join(MODELOS_DIR, f"clases_{contexto}.json")
    modelo_path = os.path.join(MODELOS_DIR, f"mejor_modelo_{contexto}_seq.pth")

    with open(clases_path, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    clases = sorted(class_to_idx.keys(), key=lambda x: class_to_idx[x])

    model = crear_modelo_secuencial(len(clases), DEVICE)
    model.load_state_dict(torch.load(modelo_path, map_location=DEVICE, weights_only=True))
    model.eval()

    files = glob.glob(os.path.join(DATASETS_DIR, "LSC70_SEQUENTIAL", "*.npy"))
    rng = np.random.default_rng(42)
    sample = rng.choice(files, size=min(n, len(files)), replace=False)

    aciertos = 0
    print(f"=== Verificando {len(sample)} muestras  (contexto={contexto}, seq_len={SEQUENCE_LENGTH}) ===")
    for f in sample:
        base = os.path.basename(f).replace(".npy", "")
        parts = base.split("_", 1)
        if len(parts) < 2:
            continue
        clase = parts[1]
        if clase not in class_to_idx:
            continue

        data = np.load(f).astype(np.float32)
        seq = _pad(data, SEQUENCE_LENGTH)
        tensor = torch.from_numpy(seq).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            vals, idxs = torch.topk(probs, k=3)
        top3 = [(clases[int(i)], float(v)) for v, i in zip(vals, idxs)]
        pred = top3[0][0]
        ok = pred == clase
        if ok:
            aciertos += 1
        mark = "OK" if ok else "XX"
        print(f"[{mark}] {base:30s} real={clase:8s}  top3={top3}")

    print(f"\nResumen: {aciertos}/{len(sample)} aciertos ({100*aciertos/max(1,len(sample)):.1f}%)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--contexto", default=CONTEXTO_DEFAULT)
    args = p.parse_args()
    main(args.n, args.contexto)
