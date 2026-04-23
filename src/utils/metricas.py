"""Metricas de evaluacion compartidas."""

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def calcular_accuracy(outputs, labels):
    """Accuracy de un batch (uso dentro del loop de entrenamiento)."""
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    total   = labels.size(0)
    return correct, total


def evaluar_modelo(model, dataloader, device):
    """Devuelve (all_preds, all_labels) sobre todo el dataloader."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels


def reporte_clasificacion(all_labels, all_preds, nombres_clases, guardar_en=None):
    """Imprime classification_report + confusion_matrix, opcionalmente lo guarda."""
    acc = accuracy_score(all_labels, all_preds) * 100
    reporte = classification_report(
        all_labels, all_preds,
        target_names=nombres_clases, zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds)

    print("\n" + "=" * 60)
    print("  REPORTE DE CLASIFICACION")
    print("=" * 60)
    print(f"\n  Accuracy global: {acc:.2f}%\n")
    print(reporte)

    if guardar_en:
        with open(guardar_en, "w", encoding="utf-8") as f:
            f.write(f"Accuracy global: {acc:.2f}%\n\n")
            f.write(reporte)
        print(f"  Reporte guardado en: {guardar_en}")

    return {"accuracy": acc, "reporte": reporte, "confusion_matrix": cm}
