import os
import cv2
import numpy as np

# Path to your dataset
data_dir = "AtoZ_3.1"   # change only if your folder name differs

if not os.path.exists(data_dir):
    print("❌ Dataset path not found:", data_dir)
else:
    print("✅ Dataset folder found:", data_dir)
    print("Subfolders:", os.listdir(data_dir))
# Read all class folders (A–Z)
labels = sorted(os.listdir(data_dir))
print("Detected classes:", labels)

data = []
target = []

# Loop through each class
for i, label in enumerate(labels):
    folder_path = os.path.join(data_dir, label)
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (64, 64))  # resize for model
        data.append(img)
        target.append(i)

# Convert to NumPy arrays
data = np.array(data).reshape(-1, 64, 64, 1)
target = np.array(target)

# Save as .npy
np.save("images.npy", data)
np.save("labels.npy", target)

print("✅ Dataset saved successfully as images.npy and labels.npy")
print("Total samples:", len(data))

print("Total images loaded:", len(images))
print("Total labels loaded:", len(labels))