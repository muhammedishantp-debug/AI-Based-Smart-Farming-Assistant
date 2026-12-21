
import os
import pandas as pd

DATASET_PATH = r"D:\KrishiSahayi_Data"

records = []

crop_folders = {
    "Banana": "banana",
    "Rice": "rice",
    "PlantVillage": "plantvillage"
}

for folder, crop_name in crop_folders.items():

    crop_path = os.path.join(DATASET_PATH, folder)

    if not os.path.exists(crop_path):
        print(f"Folder not found: {crop_path}")
        continue

    for root, dirs, files in os.walk(crop_path):

        for file in files:

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                image_path = os.path.join(root, file)

                disease_label = os.path.basename(root)

                records.append({
                    "image_path": image_path,
                    "crop": crop_name,
                    "disease_label": disease_label
                })

df = pd.DataFrame(records)

output_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "leaf_image_dataset.csv"
)

df.to_csv(output_path, index=False)

print("\nDataset preparation completed!")
print("Total images:", len(df))
print("Output:", output_path)

if not df.empty:
    print("\nImages per crop:")
    print(df.groupby("crop").size())
