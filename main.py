import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# === Dataset Preparation ===
input_dir = "data"  # Update this path to your local dataset directory
categories = ['forest', 'mountain', 'music']

data = []
labels = []

print("[INFO] Loading and preprocessing images...")
for category_idx, category in enumerate(categories):
    category_path = os.path.join(input_dir, category)
    for file in os.listdir(category_path):
        img_path = os.path.join(category_path, file)
        img = imread(img_path)
        img = rgb2gray(img)
        img = resize(img, (32, 32))  # Resize to 64x64
        data.append(img.flatten())
        labels.append(category_idx)

# Convert to arrays and normalize
data = np.asarray(data)
labels = np.asarray(labels)
scaler = StandardScaler()
data = scaler.fit_transform(data)

# Train/Test Split
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)


# === Helper to plot confusion matrix ===
def plot_confusion(cm, title, cmap, categories):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=categories, yticklabels=categories)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()


# === Model definitions ===
models = {
    "Decision Tree": DecisionTreeClassifier(
        criterion="entropy", max_depth=30, min_samples_leaf=2, random_state=50),
    "Naive Bayes": GaussianNB(),
    "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=50, verbose=False)
}
cmap_colors = {"Decision Tree": "Blues", "Naive Bayes": "Greens", "MLP": "Reds"}

# === Evaluation Tracking ===
best_accuracy = 0
best_model_acc = ""
best_f1 = 0
best_model_f1 = ""

print("\n=== Model Evaluation Results ===")
for name, model in models.items():
    print(f"\n[MODEL] {name}")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    print("Accuracy:", acc)
    print("F1 Score (macro):", f1)
    print("Classification Report:\n", classification_report(
        y_test, y_pred, target_names=categories, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, f"{name} Confusion Matrix", cmap_colors[name], categories)

    # Track best accuracy
    if acc > best_accuracy:
        best_accuracy = acc
        best_model_acc = name

    # Track best F1-score
    if f1 > best_f1:
        best_f1 = f1
        best_model_f1 = name

# === Show all plots at the end ===
plt.show(block=False)
plt.pause(2)  # show plots briefly
plt.close('all')

# === Summary of best performances ===
print("\n=== Summary ===")
print(f"Best Accuracy: {best_accuracy:.4f} by {best_model_acc}")
print(f"Best F1 Score: {best_f1:.4f} by {best_model_f1}")
