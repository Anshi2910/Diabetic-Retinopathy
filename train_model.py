# =========================================================
# TRAIN MODEL - EfficientNetB0
# =========================================================
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay


import tensorflow as tf
import pandas as pd
import cv2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam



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
BATCH_SIZE = 16
EPOCHS = 10
NUM_CLASSES = 5

# =========================
# LOAD CSV FILES
# =========================

train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")

train_df['diagnosis'] = train_df['diagnosis'].astype(str)
val_df['diagnosis'] = val_df['diagnosis'].astype(str)

# Add .png if missing
if not train_df['id_code'][0].endswith(".png"):
    train_df['id_code'] = train_df['id_code'] + ".png"
    val_df['id_code'] = val_df['id_code'] + ".png"

# =========================
# DATA AUGMENTATION
# =========================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

# =========================
# TRAIN GENERATOR
# =========================

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    directory="train_images",
    x_col="id_code",
    y_col="diagnosis",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# =========================
# VALIDATION GENERATOR
# =========================

val_generator = val_datagen.flow_from_dataframe(
    dataframe=val_df,
    directory="val_images",
    x_col="id_code",
    y_col="diagnosis",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# =========================
# LOAD EFFICIENTNETB0
# =========================

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# =========================
# BUILD MODEL
# =========================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# =========================
# COMPILE MODEL
# =========================

model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN MODEL
# =========================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)
# =========================
# EVALUATE MODEL
# =========================

loss, accuracy = model.evaluate(val_generator)

print("\nValidation Accuracy:", accuracy)

# =========================
# PREDICTIONS
# =========================

predictions = model.predict(val_generator)

y_pred = np.argmax(predictions, axis=1)

y_true = val_generator.classes

# =========================
# CLASSIFICATION REPORT
# =========================

print("\nClassification Report:\n")

report = classification_report(y_true, y_pred)

print(report)

with open("classification_report.txt", "w") as f:
    f.write(report)
# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ]
)

fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(cmap="Blues", ax=ax, values_format='d')

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# ACCURACY GRAPH
# =========================

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Training Accuracy')

plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Model Accuracy')

plt.xlabel('Epoch')

plt.ylabel('Accuracy')

plt.legend()

plt.savefig("accuracy_graph.png")

plt.show()

# =========================
# LOSS GRAPH
# =========================

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label='Training Loss')

plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Model Loss')

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.legend()

plt.savefig("loss_graph.png")

plt.show()

# =========================
# SAVE MODEL
# =========================

model.save("dr_efficientnetb0.h5")

print("\nModel Saved Successfully!")