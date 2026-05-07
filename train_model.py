import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

print("🚀 Loading dataset...")

X = np.load("images.npy")
y = np.load("labels.npy")

print("✅ Dataset loaded successfully.")
print("Images shape:", X.shape)
print("Labels shape:", y.shape)

# Normalize and prepare data
X = X / 255.0
y = to_categorical(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build CNN model
print("🧠 Building CNN model...")
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=X.shape[1:]),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1], activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
print("🏋️ Training model...")
history = model.fit(X_train, y_train, epochs=15, validation_data=(X_test, y_test))

# Save model
model.save("sign_language_model.h5")
print("✅ Model saved as 'sign_language_model.h5'")