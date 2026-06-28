import joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from utility import splitDataset, storeDataAsCSV, loadData, preprocessLabels

# Task 7: Call the Function - Extract landmarks and save to CSV
def prepareData():
    import os
    import mediapipe as mp
    data_dir = os.path.join('data', 'parent')
    pose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

    train_data, test_data = splitDataset(data_dir)

    # Task 5: Verify the Split
    print(f"Training samples: {len(train_data)}")
    print(f"Testing samples: {len(test_data)}")

    storeDataAsCSV(train_data, 'train_landmarks.csv', pose)
    storeDataAsCSV(test_data, 'test_landmarks.csv', pose)

    pose.close()
    print("Landmark extraction complete.")

# Task 9: Build and Train the Model
def buildAndTrain():
    X_train, y_train = loadData('train_landmarks.csv')
    y_train_encoded, label_encoder = preprocessLabels(y_train)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective='multi:softmax',
        num_class=len(label_encoder.classes_),
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )
    model.fit(X_train, y_train_encoded)

    print("Model training complete.")
    return model, label_encoder

# Task 10: Test the Classifier
def testClassifier(model, label_encoder):
    X_test, y_test = loadData('test_landmarks.csv')
    y_test_encoded = label_encoder.transform(y_test)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test_encoded, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")

    return accuracy

# Task 11: Save the Model
def saveModel(model, label_encoder, model_path='yoga_pose_model.pkl', encoder_path='label_encoder.pkl'):
    joblib.dump(model, model_path)
    joblib.dump(label_encoder, encoder_path)
    print(f"Model saved to {model_path}")
    print(f"Label encoder saved to {encoder_path}")

# Task 12: Use the Model
def loadModel(model_path='yoga_pose_model.pkl', encoder_path='label_encoder.pkl'):
    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
    return model, label_encoder


if __name__ == '__main__':
    # Task 7: Prepare the data
    prepareData()

    # Task 9: Build and train
    model, label_encoder = buildAndTrain()

    # Task 10: Test
    testClassifier(model, label_encoder)

    # Task 11: Save
    saveModel(model, label_encoder)
