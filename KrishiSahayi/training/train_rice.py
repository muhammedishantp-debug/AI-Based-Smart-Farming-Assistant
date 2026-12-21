
import os
import json
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Dataset and output paths
CSV_PATH = r"D:\KrishiSahayi_Data\leaf_dataset.csv"
OUTPUT_DIR = r"D:\KrishiSahayi_Data\models\rice"

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 5

print("Loading rice dataset...")

df = pd.read_csv(CSV_PATH)
df = df[df["crop"] == "Rice"].copy()

print("Total rice images:", len(df))

# Encode disease classes
encoder = LabelEncoder()
df["label"] = encoder.fit_transform(df["class_label"])

class_names = encoder.classes_.tolist()

print("Rice disease classes:", class_names)

# Split into training, validation and testing
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))


def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.float32)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    return image, label


def create_dataset(dataframe, shuffle=False):

    paths = dataframe["image_path"].values
    labels = dataframe["label"].values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if shuffle:
        dataset = dataset.shuffle(len(dataframe))

    dataset = dataset.map(
        load_image,
        num_parallel_calls=1
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset


train_ds = create_dataset(train_df, shuffle=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

print("Loading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Build the classifier
inputs = tf.keras.Input(shape=(224, 224, 3))

x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.1)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Starting Rice model training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Evaluate model
print("Evaluating Rice test dataset...")

loss, accuracy = model.evaluate(test_ds)

print("Rice test accuracy:", round(accuracy * 100, 2), "%")

# Save model
model.save(
    os.path.join(OUTPUT_DIR, "rice_model.keras")
)

# Save disease class names
with open(
    os.path.join(OUTPUT_DIR, "class_names.json"),
    "w",
    encoding="utf-8"
) as file:

    json.dump(class_names, file, indent=4)

print("\nRice model trained successfully!")
print("Saved location:", OUTPUT_DIR)
