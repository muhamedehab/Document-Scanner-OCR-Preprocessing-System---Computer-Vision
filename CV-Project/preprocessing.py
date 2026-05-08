import cv2
import numpy as np

def preprocess_image(image_path):

    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gaussian = cv2.GaussianBlur(gray, (5,5), 0)

    median = cv2.medianBlur(gray, 5)

    return img, gray, gaussian, median