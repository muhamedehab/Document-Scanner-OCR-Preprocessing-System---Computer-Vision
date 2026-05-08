import cv2
import numpy as np

def detect_harris(gray, original):

    gray = np.float32(gray)

    dst = cv2.cornerHarris(gray, 2, 3, 0.04)

    result = original.copy()

    result[dst > 0.01 * dst.max()] = [0,0,255]

    return result