# Guia de trabajo para Codex

## 1. Descripcion del proyecto

Agro-pests es un proyecto de Machine Learning aplicado a agricultura.

El objetivo tecnico es clasificar imagenes de plagas agricolas usando PyTorch y una arquitectura ResNet-18 con transfer learning.

## 2. Objetivo de trabajo con Codex

Codex debe ayudar a mejorar este proyecto como portafolio tecnico, paso a paso.

El foco no es solo entregar codigo, sino ensenar el proceso: explicar que se cambia, por que se cambia y como probar que el cambio funciona.

Cada intervencion debe dejar claro:

- que problema se esta resolviendo,
- que archivos se modifican,
- por que la solucion es adecuada,
- como validar el resultado.

## 3. Reglas de trabajo

- Primero planificar, luego modificar.
- Hacer cambios pequenos y revisables.
- Trabajar con un objetivo por commit.
- No agregar datasets, modelos, checkpoints ni archivos pesados al repositorio.
- Mantener compatibilidad con Python 3.11.
- Priorizar claridad sobre complejidad.
- Evitar refactors grandes si una mejora pequena resuelve el problema.
- Explicar las decisiones tecnicas con lenguaje claro y practico.

## 4. Archivos importantes

- `README.md`: documentacion principal del proyecto, uso y resultados.
- `requirements.txt`: dependencias de Python necesarias para ejecutar el proyecto.
- `src/download_data.py`: descarga y organiza el dataset desde Kaggle.
- `src/split_data.py`: divide el dataset en train, validation y test.
- `src/train.py`: entrena el modelo ResNet-18.
- `src/predict.py`: carga el modelo entrenado y predice una imagen.
- `.devcontainer/`: configuracion del entorno de desarrollo en VS Code.
- `AgroPests_MiniProyecto.ipynb`: notebook principal para aprendizaje y exploracion.

## 5. Comandos principales

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Descargar y organizar datos:

```bash
python src/download_data.py
```

Crear split de datos:

```bash
python src/split_data.py
```

Entrenar modelo:

```bash
WORKERS=0 BATCH=16 EPOCHS=3 python src/train.py
```

Probar una prediccion:

```bash
python src/predict.py "data/split/test/wasp/wasp (671).jpg"
```

## 6. Definicion de listo

Una mejora esta lista cuando:

- el codigo corre sin errores,
- el cambio es pequeno y entendible,
- se explica que se cambio,
- se explica como probarlo,
- `README.md` se actualiza si cambia el uso,
- `git status` queda limpio despues del commit.

## 7. Estilo de commits sugerido

Usar commits con prefijos claros:

- `docs:` para cambios de documentacion.
- `chore:` para mantenimiento, configuracion o limpieza.
- `refactor:` para reorganizar codigo sin cambiar comportamiento.
- `feat:` para nuevas funcionalidades.
- `fix:` para correcciones de errores.
