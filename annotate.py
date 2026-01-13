import os
import cv2
import mediapipe as mp
import json
from tqdm import tqdm

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# Base directories
original_image_dir = '/Users/shermanwee/Documents/Gretchen/gesture_images'
augmented_image_dir = '/Users/shermanwee/Documents/Gretchen/augmented_images'

# Function to get all image files from a directory and its subdirectories
def get_image_files(base_dir):
    image_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
    return image_files

# Get combined list of image files from both directories
image_files = get_image_files(original_image_dir) + get_image_files(augmented_image_dir)

annotations = []

# Iterate through images and annotate with a progress bar
for img_path in tqdm(image_files, desc="Processing images"):
    image = cv2.imread(img_path)
    
    if image is None:
        print(f"Error: Unable to load image {img_path}")
        continue
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
        
        # Display the image and hand landmarks for visual confirmation
        annotated_image = image.copy()
        for lm in hand_landmarks.landmark:
            cx, cy = int(lm.x * image.shape[1]), int(lm.y * image.shape[0])
            cv2.circle(annotated_image, (cx, cy), 5, (0, 255, 0), -1)
        
        cv2.imshow('Annotated Image', annotated_image)
        cv2.waitKey(1)  # Display each image for 1 millisecond
        
        # Get the label from the subfolder name
        label = os.path.basename(os.path.dirname(img_path))
        annotations.append({'image': os.path.relpath(img_path, start=original_image_dir), 'landmarks': landmarks, 'label': label})

cv2.destroyAllWindows()

# Save annotations to a JSON file
with open('hand_gesture_annotations.json', 'w') as f:
    json.dump(annotations, f, indent=4)

print("Annotations saved successfully.")
