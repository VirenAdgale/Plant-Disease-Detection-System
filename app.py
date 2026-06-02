from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

# Load trained model ONCE
model = tf.keras.models.load_model("model/Plant_model.h5")

print("Model output shape:", model.output_shape)


NUM_CLASSES = model.output_shape[-1]
CLASS_NAMES = [f"Class_{i}" for i in range(NUM_CLASSES)]


def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            image = Image.open(file)
            processed = preprocess_image(image)

            
            preds = model.predict(processed)[0]
            class_index = int(np.argmax(preds))

            if class_index < len(CLASS_NAMES):
                prediction = CLASS_NAMES[class_index]
                confidence = round(float(preds[class_index]) * 100, 2)
            else:
                prediction = "Unknown Class"
                confidence = 0.0

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
