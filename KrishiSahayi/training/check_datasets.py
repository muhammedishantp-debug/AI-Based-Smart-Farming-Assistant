
import os

BASE = r"D:\KrishiSahayi_Data"

crop_folders = {
    "Banana": os.path.join(BASE, "Banana"),
    "Rice": os.path.join(BASE, "Rice"),
    "Tomato": os.path.join(BASE, "PlantVillage-Dataset", "raw", "color"),
    "Potato": os.path.join(BASE, "PlantVillage-Dataset", "raw", "color"),
    "Maize": os.path.join(BASE, "PlantVillage-Dataset", "raw", "color"),
    "Capsicum": os.path.join(BASE, "PlantVillage-Dataset", "raw", "color"),
    "Grapes": os.path.join(BASE, "PlantVillage-Dataset", "raw", "color")
}

keywords = {
    "Tomato": ["Tomato"],
    "Potato": ["Potato"],
    "Maize": ["Corn_(maize)"],
    "Capsicum": ["Pepper,_bell"],
    "Grapes": ["Grape"]
}

extensions = (".jpg", ".jpeg", ".png")

for crop, path in crop_folders.items():
    print(f"\n========== {crop} ==========")

    if not os.path.exists(path):
        print("Folder not found!")
        continue

    total = 0

    if crop in ["Banana", "Rice"]:
        folders = [
            os.path.join(path, d)
            for d in os.listdir(path)
            if os.path.isdir(os.path.join(path, d))
        ]
    else:
        folders = [
            os.path.join(path, d)
            for d in os.listdir(path)
            if os.path.isdir(os.path.join(path, d))
            and any(k in d for k in keywords[crop])
        ]

    for folder in folders:
        count = sum(
            1 for f in os.listdir(folder)
            if f.lower().endswith(extensions)
        )
        total += count
        print(f"{os.path.basename(folder)}: {count} images")

    print("TOTAL:", total)
