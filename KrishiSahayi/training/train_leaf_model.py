"""Train one MobileNetV2 transfer-learning classifier.
Folder format:
data/leaf_images/rice/train/<class_name>/*.jpg
data/leaf_images/rice/validation/<class_name>/*.jpg
data/leaf_images/rice/test/<class_name>/*.jpg
Repeat for banana. Run: python training/train_leaf_model.py rice
"""
from pathlib import Path
import json
import sys
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
crop = sys.argv[1].lower() if len(sys.argv) > 1 else "rice"
if crop not in {"rice", "banana"}:
    raise ValueError("Crop must be rice or banana.")
base = ROOT / "data" / "leaf_images" / crop
train_dir, val_dir, test_dir = base / "train", base / "validation", base / "test"
for folder in (train_dir, val_dir, test_dir):
    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

IMG = (224, 224)
BATCH = 32
train = keras.utils.image_dataset_from_directory(train_dir, image_size=IMG, batch_size=BATCH)
val = keras.utils.image_dataset_from_directory(val_dir, image_size=IMG, batch_size=BATCH, shuffle=False)
test = keras.utils.image_dataset_from_directory(test_dir, image_size=IMG, batch_size=BATCH, shuffle=False)
classes = train.class_names
if val.class_names != classes or test.class_names != classes:
    raise ValueError("Train, validation and test class folders must have identical names.")
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "models" / f"{crop}_classes.json").write_text(json.dumps(classes), encoding="utf-8")

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
])
base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False
inputs = keras.Input(shape=(*IMG, 3))
x = augment(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)]
history = model.fit(train, validation_data=val, epochs=20, callbacks=callbacks)
loss, accuracy = model.evaluate(test)
print(f"Test loss: {loss:.4f}; test accuracy: {accuracy:.4f}")
model.save(ROOT / "models" / f"{crop}_model.keras")
print("Class order:", classes)
