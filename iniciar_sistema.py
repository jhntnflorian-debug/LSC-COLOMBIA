"""
Script de inicio rapido para el Sistema LSC Pro SOTA.
Lanza el sistema con el contexto optimizado de 5 palabras.
"""

import os
import subprocess
import sys
from config import resumen

def iniciar():
    # 1. Mostrar resumen de configuracion
    resumen()
    
    # 2. Verificar que el modelo Pro exista
    modelo_path = os.path.join("modelos_guardados", "mejor_modelo_saludos_seq.pth")
    if not os.path.exists(modelo_path):
        print(f"\n[!] ADVERTENCIA: No se encontro el modelo Pro en {modelo_path}")
        print("[!] Asegurate de haber corrido el entrenamiento.")
    
    # 3. Lanzar el sistema principal
    # Usamos el contexto 'saludos' (HOLA, BUENAS, TARDES, NOCHES, NOMBRE)
    print("\n[INFO] Iniciando orquestador LSC Pro...")
    
    cmd = [
        sys.executable, 
        "main_ia_avanzada.py", 
        "--contexto", "saludos",
        "--debug" # Activado para ver confianza y movimiento
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n[OK] Sistema cerrado por el usuario.")
    except Exception as e:
        print(f"\n[ERROR] Error al iniciar el sistema: {e}")

if __name__ == "__main__":
    iniciar()
