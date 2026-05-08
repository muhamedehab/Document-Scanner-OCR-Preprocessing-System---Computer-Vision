import cv2
import numpy as np

from sklearn.metrics import precision_score, recall_score

from preprocessing import preprocess_image
from harris import detect_harris
from pyramid import build_pyramid
from sift_module import sift_features
from segmentation import segment_image
from classifier import train_classifier

image_path = "dataset/receipts/sample.jpg"

img, gray, gaussian, median = preprocess_image(image_path)

# Harris Corner Detection
harris = detect_harris(gray, img)

# Pyramid
p1, p2 = build_pyramid(img)

# SIFT Matching
img2 = cv2.imread("dataset/invoices/80701130.jpg")

sift, matching_accuracy = sift_features(img, img2)

# Segmentation
segmented = segment_image(gray)

# Classification
accuracy = train_classifier("dataset")

# =========================
# Evaluation Metrics
# =========================


# IoU
binary_original = gray > 100
binary_segmented = segmented > 150
intersection = np.logical_and(binary_original, binary_segmented)
union = np.logical_or(binary_original, binary_segmented)

iou = np.sum(intersection) / np.sum(union)

# Precision & Recall
y_true = binary_original.flatten()
y_pred = binary_segmented.flatten()

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

# =========================
# Print Results
# =========================

print("Matching Accuracy:", matching_accuracy)

print("IoU:", iou)

print("Precision:", precision)

print("Recall:", recall)

print("Classification Accuracy:", accuracy)

# =========================
# Save and Display Outputs
# =========================

cv2.imwrite("outputs/original.jpg", img)
cv2.imshow("Original", img)

cv2.imwrite("outputs/gaussian.jpg", gaussian)
cv2.imshow("Gaussian Filter", gaussian)

cv2.imwrite("outputs/median.jpg", median)
cv2.imshow("Median Filter", median)

cv2.imwrite("outputs/harris.jpg", harris)
cv2.imshow("Harris", harris)

cv2.imwrite("outputs/sift.jpg", sift)
cv2.imshow("SIFT", sift)

cv2.imwrite("outputs/segmentation.jpg", segmented)
cv2.imshow("Segmentation", segmented)

cv2.imwrite("outputs/pyramid1.jpg", p1)
cv2.imshow("Pyramid 1", p1)

cv2.imwrite("outputs/pyramid2.jpg", p2)
cv2.imshow("Pyramid 2", p2)

cv2.waitKey(0)

cv2.destroyAllWindows()