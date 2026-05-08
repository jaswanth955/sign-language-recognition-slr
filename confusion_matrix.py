import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model("models/slr_model.h5")

# -----------------------------
# LOAD CLASS NAMES
# -----------------------------
class_names = np.load("models/class_names.npy")

# -----------------------------
# LOAD DATA
# -----------------------------
X = []
y = []

PROCESSED_DIR = "processed"

print("📦 Loading processed data...")

for word in os.listdir(PROCESSED_DIR):

    word_path = os.path.join(PROCESSED_DIR, word)

    if not os.path.isdir(word_path):
        continue

    for file in os.listdir(word_path):

        if not file.endswith(".npy"):
            continue

        path = os.path.join(word_path, file)

        data = np.load(path)

        # use first frame only
        frame = data[0]

        X.append(frame)
        y.append(word)

X = np.array(X)
y = np.array(y)

# -----------------------------
# PREPROCESS
# -----------------------------
X = X / 255.0
X = X.reshape(-1, 256, 256, 1)

# -----------------------------
# ENCODE LABELS
# -----------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# -----------------------------
# PREDICTIONS
# -----------------------------
y_pred = model.predict(X)

y_pred_classes = np.argmax(y_pred, axis=1)

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_encoded, y_pred_classes)

# -----------------------------
# PLOT
# -----------------------------
plt.figure(figsize=(12,10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.show()

# -----------------------------
# CLASSIFICATION REPORT
# -----------------------------
print("\n📊 Classification Report:\n")

print(
    classification_report(
        y_encoded,
        y_pred_classes,
        target_names=class_names
    )
)