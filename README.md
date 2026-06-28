# Yoga Pose Detection with MediaPipe and XGBoost

A Flask web application that detects body landmarks from yoga pose images using Google's MediaPipe framework and classifies them into one of five yoga poses using an XGBoost classifier.

## How It Works

1. **MediaPipe Pose** (BlazePose) extracts 33 body landmarks from an image — each with x, y, z coordinates and a visibility score (132 features total).
2. **XGBoost** classifier takes those 132 features and predicts the yoga pose class.
3. **Flask** provides a web interface to upload images and view results with an annotated skeleton overlay.

## Project Structure

```
├── LandmarkLabels.csv                  # Names of the 33 MediaPipe body landmarks
├── requirements.txt                    # Python dependencies
└── PoseDetection/
    ├── app.py                          # Flask web server — handles uploads and displays results
    ├── model.py                        # Training pipeline — prepares data, trains, tests, saves model
    ├── utility.py                      # Core functions — landmark detection, dataset splitting, classification
    ├── data/parent/                    # Dataset directory (one subfolder per yoga pose class)
    ├── static/uploads/                 # Uploaded and annotated images
    └── templates/index.html            # Frontend — upload form and results display
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add the dataset

Place your five-class yoga pose dataset in `PoseDetection/data/parent/` with one subfolder per pose:

```
PoseDetection/data/parent/
├── goddess/
├── tree/
├── warrior/
├── plank/
└── downdog/
```

### 3. Train the model

```bash
cd PoseDetection
python model.py
```

This will:
- Split the dataset into 80% training and 20% testing
- Extract landmarks from all images using MediaPipe
- Train an XGBoost classifier on the landmark data
- Print the test accuracy
- Save the model (`yoga_pose_model.pkl`) and label encoder (`label_encoder.pkl`)

### 4. Run the Flask app

```bash
cd PoseDetection
python app.py
```

Open `http://localhost:5000` in your browser, upload a yoga pose image, and see the predicted pose with the landmark skeleton overlay.

## Key Libraries

| Library | Purpose |
|---------|---------|
| **mediapipe** | Detects 33 body landmarks using the BlazePose model |
| **xgboost** | Gradient boosting classifier for pose classification |
| **opencv-python** | Reads and processes images |
| **pandas** | Loads and manipulates CSV landmark data |
| **numpy** | Numerical operations on arrays |
| **scikit-learn** | Label encoding and accuracy evaluation |
| **joblib** | Saves and loads trained models efficiently |
| **flask** | Web framework for the upload and results interface |
