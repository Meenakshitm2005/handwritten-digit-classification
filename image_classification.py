
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


# 1. Load Dataset
digits = load_digits()

X = digits.images
y = digits.target

print("Dataset loaded successfully!")
print("Total images:", len(X))


# 2. Image Preprocessing using OpenCV

processed_images = []

for img in X:

    # Convert pixel values to 0-255
    img = (img * 16).astype(np.uint8)

    # Resize image
    img = cv2.resize(img, (32, 32))

    # Normalize pixel values
    img = img / 255.0

    processed_images.append(img)

X_processed = np.array(processed_images)

# Flatten images for SVM
X_processed = X_processed.reshape(len(X_processed), -1)


# 3. Brightness and Contrast Adjustment

sample = (X[0] * 16).astype(np.uint8)

enhanced = cv2.convertScaleAbs(
    sample, alpha=1.5, beta=30
)

# Apply Gaussian Blur Filter
filtered = cv2.GaussianBlur(
    enhanced, (3, 3), 0
)


# Display Original and Enhanced Images
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(sample, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(enhanced, cmap='gray')
plt.title("Enhanced Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(filtered, cmap='gray')
plt.title("Gaussian Filter")
plt.axis("off")

plt.show()


# 4. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Train SVM Model

model = SVC(kernel='linear')

model.fit(X_train, y_train)

print("Model trained successfully!")


# 6. Model Evaluation

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")


# 7. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()


# 8. Display Predictions

plt.figure(figsize=(12, 5))

for i in range(10):

    image = X_test[i].reshape(32, 32)

    prediction = model.predict(
        X_test[i].reshape(1, -1)
    )

    plt.subplot(2, 5, i + 1)

    plt.imshow(image, cmap='gray')

    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {prediction[0]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()


print("Image Classification Completed!")
