import os
from pathlib import Path

import gradio as gr
import spaces
from transformers import pipeline

# Detectar si estamos en Hugging Face ZeroGPU
DISPOSITIVO = "cuda" if os.getenv("SPACES_ZERO_GPU") else "cpu"

# Cargar el modelo de clasificación de imágenes
clasificador = pipeline(
    task="image-classification",
    model="google/mobilenet_v2_1.0_224",
    device=DISPOSITIVO,
)


@spaces.GPU
def _predecir_gpu(imagen):
    resultados = clasificador(imagen, top_k=3)
    etiquetas_porcentaje = {}
    for item in resultados:
        etiqueta = item["label"]
        porcentaje = round(item["score"] * 100, 2)
        etiquetas_porcentaje[etiqueta] = f"{porcentaje}%"
    return etiquetas_porcentaje


def clasificar(imagen):
    if imagen is None:
        return {}
    return _predecir_gpu(imagen)


# Buscar imágenes de ejemplo de forma segura
carpeta_ejemplos = Path("ejemplos")
ejemplos = (
    sorted(
        str(p)
        for p in carpeta_ejemplos.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if carpeta_ejemplos.is_dir()
    else []
)

# Crear la interfaz
demo = gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", label="Sube una imagen"),
    outputs=gr.JSON(label="Top 3 etiquetas más probables"),
    title="Clasificador de imágenes con MobileNet V2",
    description="Sube una imagen para obtener las 3 etiquetas más probables con su porcentaje.",
    examples=ejemplos or None,
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()