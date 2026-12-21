
import sys
import os

# Load the datasets package installed on D drive
sys.path.insert(0, r"D:\KrishiSahayi_Data\python_packages")

from datasets import load_dataset

OUTPUT = r"D:\KrishiSahayi_Data\Rice"

os.makedirs(OUTPUT, exist_ok=True)

print("Connecting to Rice Leaf Disease dataset...")

dataset = load_dataset(
    "Project-AgML/rice_leaf_disease_classification",
    split="train"
)

print("Dataset downloaded successfully!")
print("Total images:", len(dataset))

for index, item in enumerate(dataset):

    label = dataset.features["label"].int2str(item["label"])

    folder = os.path.join(OUTPUT, label)
    os.makedirs(folder, exist_ok=True)

    image = item["image"].convert("RGB")

    image.save(
        os.path.join(folder, f"rice_{index}.jpg"),
        quality=95
    )

    if (index + 1) % 100 == 0:
        print(f"Saved {index + 1} images")

print("\nRice dataset preparation completed!")
print("Saved location:", OUTPUT)
