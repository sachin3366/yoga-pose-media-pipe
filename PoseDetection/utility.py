import os
import csv
import cv2
import random
import shutil
import numpy as np
import pandas as pd
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Task 2: Landmark Detection with MediaPipe
def detectPose(image_path, pose):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    return results, image

# Task 3: Visualize MediaPipe's Landmarks
def visualizeLandmarks(image, results):
    annotated_image = image.copy()
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )
    return annotated_image

# Task 4: Split the Dataset
def splitDataset(data_dir, train_ratio=0.8):
    classes = sorted(os.listdir(data_dir))
    classes = [c for c in classes if os.path.isdir(os.path.join(data_dir, c))]

    train_data = []
    test_data = []

    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        images = [os.path.join(cls_dir, img) for img in images]

        random.shuffle(images)
        split_idx = int(len(images) * train_ratio)
        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        for img in train_imgs:
            train_data.append((img, cls))
        for img in test_imgs:
            test_data.append((img, cls))

    return train_data, test_data

# Task 6: Store the Image Data as Text
def extractLandmarks(image_path, pose):
    results, _ = detectPose(image_path, pose)
    if results.pose_landmarks:
        landmarks = []
        for landmark in results.pose_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
        return landmarks
    return None

def storeDataAsCSV(data, output_file, pose):
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        header = []
        for i in range(33):
            header.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
        header.append('label')
        writer.writerow(header)

        for image_path, label in data:
            landmarks = extractLandmarks(image_path, pose)
            if landmarks is not None:
                row = landmarks + [label]
                writer.writerow(row)

# Task 8: Load and Preprocess the Data
def loadData(csv_file):
    df = pd.read_csv(csv_file)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y

def preprocessLabels(y):
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    return y_encoded, le

# Utility for Flask app: detect pose and return class + annotated image
def detectAndClassify(image_path, model, label_encoder, pose):
    landmarks = extractLandmarks(image_path, pose)
    if landmarks is None:
        return None, None

    landmarks_array = np.array(landmarks).reshape(1, -1)
    prediction = model.predict(landmarks_array)
    predicted_class = label_encoder.inverse_transform(prediction)[0]

    results, image = detectPose(image_path, pose)
    annotated_image = visualizeLandmarks(image, results)

    return predicted_class, annotated_image
