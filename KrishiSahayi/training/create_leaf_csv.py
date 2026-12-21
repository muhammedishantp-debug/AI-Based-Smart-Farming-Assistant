
import csv
from pathlib import Path

BASE = Path(r"D:\KrishiSahayi_Data")
PLANT = BASE / "PlantVillage-Dataset" / "raw" / "color"
OUTPUT = BASE / "leaf_dataset.csv"

extensions = {".jpg", ".jpeg", ".png"}

plant_crops = {
    "Tomato": "Tomato___",
    "Potato": "Potato___",
    "Maize": "Corn_(maize)___",
    "Capsicum": "Pepper,_bell___",
    "Grapes": "Grape___"
}

records = []

# Banana and Rice
for crop in ["Banana", "Rice"]:
    crop_path = BASE / crop

    for class_folder in crop_path.iterdir():
        if class_folder.is_dir():
            for image in class_folder.iterdir():
                if image.suffix.lower() in extensions:
                    records.append([
                        crop,
                        class_folder.name,
                        str(image)
                    ])

# PlantVillage crops
for crop, prefix in plant_crops.items():
    for class_folder in PLANT.iterdir():
        if class_folder.is_dir() and class_folder.name.startswith(prefix):
            for image in class_folder.iterdir():
                if image.suffix.lower() in extensions:
                    records.append([
                        crop,
                        class_folder.name,
                        str(image)
                    ])

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["crop", "class_label", "image_path"])
    writer.writerows(records)

print("Dataset CSV created successfully!")
print("Total images:", len(records))
print("Saved at:", OUTPUT)

