# Guía de Control de Versiones - Proyecto LSC (Gemini CLI)

Este documento contiene los comandos esenciales para respaldar tu progreso y revertir cambios en caso de que algo deje de funcionar.

## 1. Crear un Punto de Restauración (Snapshot)
Cuando el sistema esté funcionando al 100%, guarda tu progreso así:

```powershell
# Ver qué archivos han cambiado
git status

# Añadir todos los cambios al área de preparación
git add .

# Guardar con un mensaje descriptivo
git commit -m "Snapshot: Sistema funcional con 5 clases (97.1% precision) y Gemini Pro"
```

## 2. ¿Algo se rompió? Cómo volver atrás

### Opción A: Deshacer cambios que NO has guardado (Commit)
Si modificaste archivos y el sistema falló, pero no hiciste `git commit`:
```powershell
# Revierte todos los archivos al estado del último commit
git restore .
```

### Opción B: Volver a un estado anterior (Después de un Commit)
Si hiciste un commit y quieres regresar a una versión anterior:
```powershell
# Ver el historial de commits y copiar el ID (ejemplo: a1b2c3d)
git log --oneline

# Volver a ese commit específico borrando los cambios actuales
git reset --hard <ID_DEL_COMMIT>
```

## 3. Comandos de Mantenimiento

| Comando | Descripción |
| :--- | :--- |
| `git status` | Muestra qué archivos están modificados o listos para guardar. |
| `git diff` | Muestra exactamente qué líneas de código cambiaste. |
| `git log -n 5` | Muestra los últimos 5 puntos de restauración (commits). |

## 4. Ejecución del Sistema
Para validar que todo sigue funcional después de cualquier operación:
```powershell
# 1. Generar datos (opcional si ya están)
python -m src.generar_dataset_secuencial

# 2. Entrenar (si perdiste el modelo)
python -m src.entrenar_secuencial --epochs 50

# 3. Ejecutar sistema principal
python main_ia_avanzada.py
```
