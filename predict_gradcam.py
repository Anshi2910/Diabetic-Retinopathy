# =========================================================
# PREDICT + GRAD-CAM
# =========================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model

# =========================
# CROP BLACK BACKGROUND
# =========================

def crop_retina(image):

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)

    x, y, w, h = cv2.boundingRect(coords)

    cropped = image[y:y+h, x:x+w]

    return cropped
# =========================
# CONSTANTS
# =========================

IMG_SIZE = 224

# =========================
# LOAD MODEL
# =========================

model = load_model("dr_efficientnetb0.h5")

print("Model Loaded Successfully!")

# =========================
# IMAGE PATH
# =========================

IMAGE_PATH = "sample.png"

# Put any retina image here

# =========================
# LOAD IMAGE
# =========================

img = cv2.imread(IMAGE_PATH)

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Crop retina
img = crop_retina(img)

# Resize
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

img_array = np.array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)

# =========================
# PREDICTION
# =========================

predictions = model.predict(img_array)

classes = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

predicted_class = np.argmax(predictions[0])

predicted_label = classes[predicted_class]

confidence = np.max(predictions[0]) * 100

print("\nPrediction:", predicted_label)

print("Confidence: {:.2f}%".format(confidence))

# =========================================================
# ==================== GRAD-CAM ===========================
# =========================================================

last_conv_layer_name = "top_conv"

grad_model = Model(
    [model.inputs],
    [model.get_layer(last_conv_layer_name).output, model.output]
)

# Gradient Tape
with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model(img_array)

    loss = predictions[:, predicted_class]

# Gradients
grads = tape.gradient(loss, conv_outputs)

# Mean gradients
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]

# Heatmap
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(heatmap, 0)

heatmap /= np.max(heatmap)

# Resize heatmap
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))

# =========================
# DISPLAY RESULTS
# =========================

original_img = cv2.imread(IMAGE_PATH)

original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

original_img = crop_retina(original_img)

original_img = cv2.resize(original_img, (IMG_SIZE, IMG_SIZE))

plt.figure(figsize=(10, 5))

# Original Image
plt.subplot(1, 2, 1)

plt.imshow(original_img)

plt.title("Original Retina Image")

plt.axis('off')

# Grad-CAM
plt.subplot(1, 2, 2)

plt.imshow(original_img)

plt.imshow(heatmap, cmap='jet', alpha=0.5)

plt.title("Grad-CAM Heatmap")

plt.axis('off')

# Save heatmap
plt.savefig("gradcam_output.png")

plt.show()

print("\nGrad-CAM saved as gradcam_output.png")