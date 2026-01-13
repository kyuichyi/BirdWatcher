import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import cv2
import mediapipe as mp  # Import MediaPipe
from sklearn.model_selection import train_test_split

# Load annotations
with open('hand_gesture_annotations.json', 'r') as f:
    annotations = json.load(f)

# Prepare data
landmarks = []
labels = []
label_to_index = {}

for annotation in annotations:
    landmarks.append([coord for lm in annotation['landmarks'] for coord in lm])
    label = annotation['label']
    if label not in label_to_index:
        label_to_index[label] = len(label_to_index)
    labels.append(label_to_index[label])

# Convert to numpy arrays
landmarks = np.array(landmarks)
labels = np.array(labels)

# Convert labels to categorical format
num_classes = len(label_to_index)
labels = to_categorical(labels, num_classes)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(landmarks, labels, test_size=0.2, random_state=42)

# Build the model
model = Sequential([
    Dense(256, activation='relu', input_shape=(landmarks.shape[1],)),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test))

# Save the model
model.save('hand_gesture_model.keras')
print("Model trained and saved successfully.")

# Function to map label indices back to labels
index_to_label = {v: k for k, v in label_to_index.items()}

def predict(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image {image_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Initialize MediaPipe hands module
    mp_hands = mp.solutions.hands
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            landmarks = landmarks.reshape(1, -1)
            prediction = model.predict(landmarks)
            predicted_label = index_to_label[np.argmax(prediction)]
            print(f"Predicted label: {predicted_label}")
        else:
            print("No hand detected.")

# Test the predict function with an example image
predict('./example_image.jpg')  # Replace with the actual path to your test image

def predict(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image {image_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Initialize MediaPipe hands module
    mp_hands = mp.solutions.hands
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            landmarks = landmarks.reshape(1, -1)
            prediction = model.predict(landmarks)
            predicted_label = index_to_label[np.argmax(prediction)]
            print(f"Predicted label: {predicted_label}")
        else:
            print("No hand detected.")

# Test the predict function with an example image
predict('./example_image.jpeg')  # Replace with the actual path to your test image