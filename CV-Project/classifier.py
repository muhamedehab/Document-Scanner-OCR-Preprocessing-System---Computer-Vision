import os
import cv2
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_data(dataset_path):

    data = []
    labels = []

    classes = os.listdir(dataset_path)

    for label in classes:

        folder = os.path.join(dataset_path, label)

        for file in os.listdir(folder):

            path = os.path.join(folder, file)

            img = cv2.imread(path, 0)

            if img is None:
                continue

            img = cv2.resize(img, (64,64))

            data.append(img.flatten())

            labels.append(label)

    return np.array(data), np.array(labels)

def train_classifier(dataset_path):

    X, y = load_data(dataset_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.02,
        random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=1)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return accuracy