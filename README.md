# Handwritten Digit Recognition using OpenCV and SVM

## 1. Project Overview

This project implements a simple image classification system using OpenCV and Machine Learning. It recognizes handwritten digits (0–9) using a Support Vector Machine (SVM) classifier.

The project also demonstrates basic image processing techniques such as resizing, normalization, brightness and contrast adjustment, and Gaussian filtering.

## 2. Objectives

- Build a handwritten digit classification system.
- Perform image preprocessing using OpenCV.
- Apply image enhancement techniques.
- Train an SVM classification model.
- Evaluate the model using accuracy and a confusion matrix.
- Visualize original, enhanced, and predicted images.

## 3. Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Seaborn

## 4. Dataset

The project uses the built-in Digits dataset from Scikit-learn.

- Total images: 1,797
- Number of classes: 10 (digits 0–9)
- Original image dimensions: 8 × 8 pixels
- Image type: Grayscale

## 5. Image Processing Techniques

### Grayscale
The dataset contains grayscale images, so no additional color conversion is required.

### Resizing
Images are resized from 8 × 8 to 32 × 32 pixels using OpenCV.

### Normalization
Pixel values are normalized to the range 0–1.

### Brightness and Contrast Adjustment
`cv2.convertScaleAbs()` is used to adjust image brightness and contrast.

### Gaussian Filtering
`cv2.GaussianBlur()` is applied to demonstrate image smoothing and noise reduction.

## 6. Model Development

A Support Vector Machine (SVM) with a linear kernel is used for classification.

The dataset is divided into:
- 80% training data
- 20% testing data

The model learns patterns from the training images and predicts the digits in the testing images.

## 7. Model Evaluation

The model is evaluated using:

- Accuracy Score
- Confusion Matrix
- Actual versus predicted digit visualization

The execution output displays the model's measured accuracy and classification results.

## 8. Project Structure

```text
Image_Classification/
│
├── image_classification.py
├── requirements.txt
└── README.md
```

## 9. Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 10. How to Run

Execute the following command:

```bash
python image_classification.py
```

## 11. Expected Outputs

The program displays:

1. Original handwritten digit image.
2. Brightness and contrast enhanced image.
3. Gaussian filtered image.
4. Model accuracy.
5. Confusion matrix heatmap.
6. Actual and predicted digit labels.

## 12. Conclusion

This project demonstrates how OpenCV and Machine Learning can be combined to build a basic image classification system. It provides practical experience in image preprocessing, enhancement, model training, prediction, and evaluation.

The implementation can be extended to recognize more complex images and real-world objects.
