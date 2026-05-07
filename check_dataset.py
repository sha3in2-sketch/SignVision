import numpy as np
import os

print("images.npy exists:", os.path.exists("images.npy"))
print("labels.npy exists:", os.path.exists("labels.npy"))

if os.path.exists("images.npy") and os.path.exists("labels.npy"):
    X = np.load("images.npy")
    y = np.load("labels.npy")
    print("✅ Images shape:", X.shape)
    print("✅ Labels shape:", y.shape)
else:
    print("⚠️ One or both dataset files are missing.")