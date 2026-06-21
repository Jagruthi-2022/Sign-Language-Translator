Sign Language Translator

Overview
This project is a Sign Language Translator that recognizes hand gestures and converts them into corresponding alphabet signs using Machine Learning. The system uses MediaPipe for hand landmark detection and a Random Forest classifier for gesture recognition.

Features
Real-time hand detection using MediaPipe.
Extraction of 21 hand landmarks from webcam input.
Landmark normalization for improved model performance.
Sign classification using Random Forest.
Live prediction of sign language gestures.

Tech Stack
Python
OpenCV
MediaPipe
NumPy
Scikit-learn (Random Forest)
pandas

Workflow
Capture hand images using a webcam.
Detect hand landmarks with MediaPipe.
Normalize landmark coordinates relative to the wrist position.
Train a Random Forest classifier on the extracted landmark data.
Perform real-time gesture prediction from live video input.

Dataset
Custom dataset collected using a webcam.
Approximately 500+ samples per sign class.
Features consist of normalized hand landmark coordinates.

Model
Algorithm: Random Forest Classifier
Input Features: 21 hand landmarks (x, y, z  coordinates) for each hand 
Output: Predicted sign language alphabet

Results
The model achieved high accuracy on the validation dataset and successfully performs real-time sign recognition using hand landmark features.