import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import ImageOps

MODELS = Path(__file__).resolve().parent / "models"
cnn_model = tf.keras.models.load_model(MODELS / "fashion_cnn.keras")
class_names = json.loads((MODELS / "class_names.json").read_text())


def predict_clothing(image):
    if image is None:
        return None

    # Match the training data: 28x28 grayscale
    image = ImageOps.grayscale(image)
    image = ImageOps.fit(image, (28, 28))
    array = np.array(image).astype("float32") / 255.0
    probabilities = cnn_model.predict(array.reshape(1, 28, 28, 1), verbose=0)[0]

    return {class_names[i]: float(probabilities[i]) for i in np.argsort(probabilities)[-3:][::-1]}


demo = gr.Interface(
    fn=predict_clothing,
    inputs=gr.Image(type="pil", label="Upload a clothing image"),
    outputs=gr.Label(num_top_classes=3, label="Top predictions"),
    title="Fashion Image Classifier",
    description="Works best on Fashion-MNIST style images: one item, light on a black background.",
)

if __name__ == "__main__":
    demo.launch()
