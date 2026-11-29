import gradio as gr
import torch
from transformers import pipeline

# Detectar automáticamente GPU si está disponible, o usar CPU
device = 0 if torch.cuda.is_available() else -1

# Crear el pipeline de clasificación de imágenes con el modelo solicitado
clasificador = pipeline(
    task="image-classification",
    model="google/mobilenet_v2_1.0_224",
    device=device,
)


def clasificar(imagen):
    """Recibe una imagen y devuelve un diccionario con las 3 etiquetas más probables
    y su porcentaje correspondiente.
    """
    if imagen is None:
     return {"mensaje": "Por favor, sube una imagen para comenzar."}

    resultados = clasificador(imagen, top_k=3)

    etiquetas_porcentaje = {}
    for item in resultados:
        etiqueta = item["label"]
        porcentaje = round(item["score"] * 100, 2)
        etiquetas_porcentaje[etiqueta] = f"{porcentaje}%"

    return etiquetas_porcentaje


# Interfaz de Gradio
demo = gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", label="Sube una imagen"),
    outputs=gr.Label(
        num_top_classes=3,
        label="Resultados de la clasificación"
    ),
    title="Clasificador de imágenes con MobileNet V2",
    description="Carga una fotografía y descubre qué objetos reconoce el modelo MobileNet V2. La aplicación mostrará las tres predicciones principales con su nivel de confianza.",
)

if __name__ == "__main__":
    demo.launch()
