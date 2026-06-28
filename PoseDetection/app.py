import os
import joblib
import pandas as pd
import mediapipe as mp
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from utility import detectAndClassify

# Task 0: Get Started
app = Flask(__name__)

UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Task 1: Import Libraries / Load Model and Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

model = joblib.load('yoga_pose_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Task 13: Create the Application's Frontend
@app.route('/')
def index():
    return render_template('index.html')


# Task 14: Implement the Image Upload Functionality
# Task 15: Complete the Image Uploading Process
@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']

    if file.filename == '':
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Task 16: Display Pose Detection Results
        predicted_class, annotated_image = detectAndClassify(filepath, model, label_encoder, pose)

        if predicted_class is None:
            return render_template('index.html', error='No pose landmarks detected in the image.')

        import cv2
        result_filename = 'result_' + filename
        result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
        cv2.imwrite(result_path, annotated_image)

        return render_template(
            'index.html',
            prediction=predicted_class,
            original_image=os.path.join('uploads', filename),
            result_image=os.path.join('uploads', result_filename)
        )

    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
