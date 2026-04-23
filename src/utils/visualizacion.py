"""Graficas de entrenamiento y matrices de confusion."""

import os

import matplotlib

matplotlib.use("Agg")  # backend sin GUI
import matplotlib.pyplot as plt
import seaborn as sns


def graficar_curvas(history, titulo="Entrenamiento", guardar_en=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train", color="#2196F3", linewidth=2)
    ax1.plot(epochs, history["val_loss"],   label="Val",   color="#FF5722", linewidth=2)
    ax1.set_title(f"Loss — {titulo}"); ax1.set_xlabel("Epoca"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train", color="#2196F3", linewidth=2)
    ax2.plot(epochs, history["val_acc"],   label="Val",   color="#FF5722", linewidth=2)
    ax2.set_title(f"Accuracy — {titulo}"); ax2.set_xlabel("Epoca"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if guardar_en:
        os.makedirs(os.path.dirname(guardar_en), exist_ok=True)
        plt.savefig(guardar_en, dpi=150, bbox_inches="tight")
        print(f"  Curvas guardadas en: {guardar_en}")
    plt.close(fig)


def graficar_matriz_confusion(cm, clases, titulo="Matriz de Confusion", guardar_en=None):
    fig_size = max(6, len(clases) * 0.7)
    plt.figure(figsize=(fig_size, fig_size * 0.9))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=clases, yticklabels=clases, square=True,
    )
    plt.title(titulo, fontsize=14)
    plt.xlabel("Prediccion"); plt.ylabel("Real")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    if guardar_en:
        os.makedirs(os.path.dirname(guardar_en), exist_ok=True)
        plt.savefig(guardar_en, dpi=150, bbox_inches="tight")
        print(f"  Matriz de confusion guardada en: {guardar_en}")
    plt.close()
