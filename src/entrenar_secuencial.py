"""
Entrenamiento de Fase 2 — Transformer SOTA sobre secuencias de Landmarks.

Uso:
    python -m src.entrenar_secuencial --epochs 100
"""

import argparse
import os
import glob
import json
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

from config import DATASETS_DIR, DEVICE, MODELOS_DIR, SEED, SEQUENCE_LENGTH
from src.modelo_secuencial import crear_modelo_secuencial
from src.contextos import clases_de, CONTEXTO_DEFAULT

_PER_RE = re.compile(r"(Per\d+)", re.IGNORECASE)


def _cargar_muestras(data_path, class_to_idx, sequence_length):
    """Lee todos los .npy, hace replicate-pad al tamano objetivo y devuelve (X, y, grupos, n_real)."""
    X, y, grupos, n_real = [], [], [], []
    files = sorted(glob.glob(os.path.join(data_path, "*.npy")))
    for f in files:
        base = os.path.basename(f).replace(".npy", "")
        m = _PER_RE.search(base)
        if not m:
            continue
        persona = m.group(1).lower()
        partes = base.split("_", 1)
        if len(partes) < 2:
            continue
        clase = partes[1]
        if clase not in class_to_idx:
            continue

        data = np.load(f).astype(np.float32)
        t_real = len(data)
        if t_real == 0:
            continue

        if t_real < sequence_length:
            # Replicate-pad: repetir el ultimo frame real (no ceros) para no meter basura
            ultimo = data[-1:]
            pad = np.repeat(ultimo, sequence_length - t_real, axis=0)
            sample = np.vstack([data, pad])
            real_len = t_real
        else:
            sample = data[:sequence_length]
            real_len = sequence_length

        X.append(sample)
        y.append(class_to_idx[clase])
        grupos.append(persona)
        n_real.append(real_len)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.int64),
        np.array(grupos),
        np.array(n_real, dtype=np.int64),
    )


class SequentialDataset(Dataset):
    def __init__(self, samples, labels, n_real, augment=False):
        self.samples = samples
        self.labels = labels
        self.n_real = n_real
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _augment(self, data, real_len):
        out = data.copy()
        # Solo aumentamos los frames reales; dejamos la zona replicada igual.
        real = out[:real_len]

        # 1. Ruido gaussiano leve (un poco más fuerte para robustez)
        real = real + np.random.normal(0, 0.007, real.shape).astype(np.float32)
        
        # 2. Escalamiento global (tamaño de la persona)
        real = real * np.random.uniform(0.9, 1.1)
        
        # 3. Traslacion leve uniforme (simula que la persona se mueve de lugar)
        shift = np.random.uniform(-0.05, 0.05, (1, real.shape[1])).astype(np.float32)
        real = real + shift

        # 4. Variación temporal leve (jittering de velocidad)
        if real_len > 10 and np.random.random() > 0.5:
             # Omitimos o repetimos frames aleatorios internamente para variar velocidad
             # Esto simula personas haciendo las señas más lento o más rápido, o con tirones
             idx_frames = np.sort(np.random.choice(real_len, size=real_len, replace=True))
             real = real[idx_frames]

        out[:real_len] = real
        # Propagamos el ultimo frame aumentado al pad-replicado
        if real_len < len(out):
            out[real_len:] = real[-1:]
        return out.astype(np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if self.augment:
            sample = self._augment(sample, int(self.n_real[idx]))
        return torch.from_numpy(sample), torch.tensor(self.labels[idx])


def entrenar_secuencial(epochs=100, batch_size=32, lr=1e-4, contexto=CONTEXTO_DEFAULT):
    data_path = os.path.join(DATASETS_DIR, "LSC70_SEQUENTIAL")
    classes = clases_de(contexto)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    X, y, grupos, n_real = _cargar_muestras(data_path, class_to_idx, SEQUENCE_LENGTH)
    if len(X) == 0:
        print(f"[ERROR] No se cargaron muestras desde {data_path}. Abortando.")
        return

    personas_unicas = np.unique(grupos)
    print(f"[INFO] Muestras: {len(X)}  |  Clases: {len(classes)}  |  Personas: {len(personas_unicas)}")
    print(f"[INFO] SEQUENCE_LENGTH={SEQUENCE_LENGTH} (replicate-pad de ultimo frame)")

    # Split por persona (evita data leakage)
    if len(personas_unicas) < 2:
        print("[ADVERTENCIA] Solo hay una persona; usare split aleatorio por muestra.")
        from sklearn.model_selection import train_test_split
        idx_all = np.arange(len(X))
        train_idx, val_idx = train_test_split(idx_all, test_size=0.2, random_state=SEED, stratify=y)
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train_idx, val_idx = next(gss.split(X, y, groups=grupos))

    print(f"[INFO] Train: {len(train_idx)}  |  Val: {len(val_idx)}")
    print(f"[INFO] Personas train: {len(set(grupos[train_idx]))}  |  Personas val: {len(set(grupos[val_idx]))}")

    train_ds = SequentialDataset(X[train_idx], y[train_idx], n_real[train_idx], augment=True)
    val_ds = SequentialDataset(X[val_idx], y[val_idx], n_real[val_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    num_classes = len(classes)
    model = crear_modelo_secuencial(num_classes, DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    model_save_path = os.path.join(MODELOS_DIR, f"mejor_modelo_{contexto}_seq.pth")
    clases_json = os.path.join(MODELOS_DIR, f"clases_{contexto}.json")
    with open(clases_json, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Iniciando entrenamiento por {epochs} epocas (device={DEVICE})...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(DEVICE), batch_labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

        train_acc = 100 * correct / total

        model.eval()
        val_total = 0
        val_correct = 0
        with torch.no_grad():
            for batch_data, batch_labels in val_loader:
                batch_data, batch_labels = batch_data.to(DEVICE), batch_labels.to(DEVICE)
                outputs = model(batch_data)
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_labels.size(0)
                val_correct += (predicted == batch_labels).sum().item()

        val_acc = 100 * val_correct / val_total if val_total else 0.0
        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoca [{epoch+1}/{epochs}]  Loss: {train_loss/len(train_loader):.4f}  "
                f"Train: {train_acc:.2f}%  Val: {val_acc:.2f}%  LR: {lr_now:.2e}"
            )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_save_path)

    print(f"[OK] Entrenamiento completado. Mejor Val Acc: {best_acc:.2f}%")
    
    # --- Evaluación Final Detallada ---
    print("\n[INFO] Evaluando mejor modelo en set de validación...")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data, batch_labels = batch_data.to(DEVICE), batch_labels.to(DEVICE)
            outputs = model(batch_data)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    from sklearn.metrics import classification_report, confusion_matrix
    print("\nReporte de Clasificación:")
    print(classification_report(all_labels, all_preds, target_names=classes))
    
    print(f"[INFO] Modelo guardado en: {model_save_path}")
    print(f"[INFO] Clases guardadas en: {clases_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--contexto", default=CONTEXTO_DEFAULT)
    args = p.parse_args()

    entrenar_secuencial(args.epochs, args.batch_size, args.lr, args.contexto)
