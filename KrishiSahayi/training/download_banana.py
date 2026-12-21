
import sys
import os

# Load the packages installed on D drive
sys.path.insert(0, r"D:\KrishiSahayi_Data\python_packages")

from datasets import load_dataset

OUTPUT = r"D:\KrishiSahayi_Data\Banana"

print("Connecting to banana dataset...")

dataset = load_dataset(
    "Project-AgML/banana_leaf_disease_classification",
    split="train"
)

print("Dataset downloaded!")
print("Total images:", len(dataset))

for index, item in enumerate(dataset):

    label = dataset.features["label"].int2str(item["label"])

    folder = os.path.join(OUTPUT, label)
    os.makedirs(folder, exist_ok=True)

    image = item["image"].convert("RGB")

    image.save(
        os.path.join(folder, f"banana_{index}.jpg")
    )

    if (index + 1) % 100 == 0:
        print(f"Saved {index + 1} images")

print("\nBanana dataset preparation completed!")
print("Saved location:", OUTPUT)
