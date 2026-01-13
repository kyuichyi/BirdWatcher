import cv2
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import mediapipe as mp
import json
import itertools
import time
import pygame

# Initialize pygame mixer
pygame.mixer.init()

# Load the sound
domain_expansion_sound = pygame.mixer.Sound('sounds/domain_expansion.wav')
good_job_sound = pygame.mixer.Sound('sounds/good_job.wav')

# Load the JSON annotations
with open('hand_gesture_annotations.json', 'r') as f:
    annotations = json.load(f)

# Create label_to_index and index_to_label mappings
unique_labels = sorted(set(a['label'] for a in annotations))
label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
index_to_label = {idx: label for label, idx in label_to_index.items()}

# Update index_to_label with custom labels
index_to_label.update({
    0: 'COOL KID!',
    1: 'OK CAN',
    2: 'MOSHITA!',
    3: 'GOOD JOB!',
    4: 'DOMAIN EXPANSION!!',
    5: 'PEW PEW!',
    6: '$%^* YOU!'
    # Add more mappings as needed
})

# Load the trained model
model = load_model('hand_gesture_model.keras')

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Visualization parameters
MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 2
LABEL_COLOR = (0, 255, 0)
COUNTER_COLOR = (255, 255, 255)
DETECTING_COLOR = (0, 0, 255)
DETECTING_BG_COLOR = (255, 255, 255)  # White background for detecting message
BG_COLOR = (0, 0, 0)
CONFIDENCE_THRESHOLD = 0.6  # Adjust this threshold as needed

# Initialize the counter for '$%^* YOU!' gesture and detection flag
gesture_counter = 0
gesture_detected = False

# Path to the image to display
stopswearing_img_path = 'stopswearing.jpg'

# Load the video overlay
domain_expansion_video = cv2.VideoCapture('domain_expansion.mp4')
video_frame_counter = 0

def extract_landmarks(image, hands):
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            return landmarks, hand_landmarks
    return None, None

def visualize(image, hand_landmarks, predicted_label=None, confidence=None, confidence_threshold=CONFIDENCE_THRESHOLD, detecting_message=None, gesture_counter=None, overlay_frame=None):
    # Draw landmarks and blur hand region if needed
    if hand_landmarks:
        # Draw landmarks
        mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        # Blur hand region if the gesture is "$%^* YOU!"
        if predicted_label == "$%^* YOU!" and confidence >= confidence_threshold:
            h, w, _ = image.shape
            
            # Convert normalized coordinates to pixel coordinates
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
            
            # Compute bounding box
            min_x = int(min(x_coords))
            min_y = int(min(y_coords))
            max_x = int(max(x_coords))
            max_y = int(max(y_coords))
            
            # Ensure coordinates are within image bounds
            min_x, min_y = max(0, min_x), max(0, min_y)
            max_x, max_y = min(w, max_x), min(h, max_y)
            
            # Apply Gaussian blur to the hand region
            if min_x < max_x and min_y < max_y:
                hand_region = image[min_y:max_y, min_x:max_x]
                blurred_region = cv2.GaussianBlur(hand_region, (99, 99), 30)
                image[min_y:max_y, min_x:max_x] = blurred_region

    if predicted_label and confidence is not None and confidence >= confidence_threshold:
        # Draw label only if confidence meets or exceeds the threshold
        text = f"{predicted_label} ({confidence:.2f})"
        text_location = (
            int(hand_landmarks.landmark[1].x * image.shape[1]) + MARGIN, 
            int(hand_landmarks.landmark[1].y * image.shape[0]) + MARGIN
        )
        draw_text_with_bg(image, text, text_location, LABEL_COLOR, font_scale=FONT_SIZE * 1.5, font_thickness=FONT_THICKNESS * 2)
        
        # Apply color filters based on the predicted label
        if predicted_label in ["$%^* YOU!", "PEW PEW!"]:
            color_filter = np.zeros_like(image)
            color_filter[:, :, 2] = 255  # Full intensity red
            cv2.addWeighted(color_filter, 0.5, image, 0.5, 0, image)
        elif predicted_label in ["GOOD JOB!", "MOSHITA!"]:
            color_filter = np.zeros_like(image)
            color_filter[:, :, 1] = 255  # Full intensity green
            cv2.addWeighted(color_filter, 0.5, image, 0.5, 0, image)

    # Display the counter on the bottom right corner
    if gesture_counter is not None:
        counter_text = f"Bad Gesture Count: {gesture_counter}"
        text_size = cv2.getTextSize(counter_text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SIZE, FONT_THICKNESS)[0]
        counter_location = (image.shape[1] - text_size[0] - MARGIN, image.shape[0] - MARGIN)
        draw_text_with_bg(image, counter_text, counter_location, COUNTER_COLOR)

    if detecting_message:
        # Draw detecting message
        draw_text_with_bg(image, detecting_message, (MARGIN, MARGIN * 10), DETECTING_COLOR, bg_color=DETECTING_BG_COLOR, font_scale=FONT_SIZE * 1.5, font_thickness=FONT_THICKNESS * 2)

    if overlay_frame is not None:
        # Resize the overlay to match the image size
        overlay_frame = cv2.resize(overlay_frame, (image.shape[1], image.shape[0]))
        # Blend the overlay frame with the original frame
        cv2.addWeighted(overlay_frame, 0.5, image, 0.5, 0, image)

def draw_text_with_bg(image, text, location, text_color, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=FONT_SIZE, font_thickness=FONT_THICKNESS, bg_color=BG_COLOR):
    """Draw text with a background rectangle."""
    text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
    text_x, text_y = location
    box_coords = ((text_x, text_y), (text_x + text_size[0] + MARGIN, text_y - text_size[1] - MARGIN))
    cv2.rectangle(image, box_coords[0], box_coords[1], bg_color, cv2.FILLED)
    cv2.putText(image, text, (text_x, text_y - MARGIN), font, font_scale, text_color, font_thickness)

def main():
    # Default parameters
    conf_score = 0.5
    num_hands = 1
    conf_image = None  # Initialize conf_image for non-camera use

    # Parse command line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=False, help='path to input image, if not provided use camera live feed')
    ap.add_argument('-s', '--score', required=False, help=f'score threshold (default: {conf_score})', type=float)
    ap.add_argument('-n', '--num_hands', required=False, help=f'maximum hands (default: {num_hands})', type=int)
    args = ap.parse_args()

    if args.score is not None:
        conf_score = args.score
    if args.image is not None:
        conf_image = args.image
    if args.num_hands is not None:
        num_hands = args.num_hands
    isCam = args.image is None

    # Print configuration
    print(f"Configuration:\n"
          f"  Parameters:\n"
          f"    score threshold:  {conf_score:.3f}\n"
          f"    number of hands: {num_hands}\n"
          f"  Input:\n")

    if isCam:
        print("    camera live feed\n")
    else:
        print(f"    file:        {conf_image}\n")

    # Initialize MediaPipe Hands
    hands = mp_hands.Hands(min_detection_confidence=conf_score, max_num_hands=num_hands)

    # Initialize camera if using live feed
    if isCam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

    # Setup window for display
    cv2.namedWindow("HandGestureClassifier")

    # Define the detecting message sequence
    detecting_sequence = itertools.cycle(["Detecting", "Detecting.", "Detecting..", "Detecting..."])

    # Main loop for capturing and processing frames
    global gesture_counter, gesture_detected, video_frame_counter
    domain_expansion_playing = False  # Track if the DOMAIN EXPANSION sound is playing
    good_job_playing = False

    while True:
        if gesture_counter >= 5:
            # Display the stopswearing.jpg image for 5 seconds
            stopswearing_img = cv2.imread(stopswearing_img_path)
            if stopswearing_img is not None:
                cv2.imshow("HandGestureClassifier", stopswearing_img)
                cv2.waitKey(5000)  # Display for 5 seconds

            # Reset the gesture counter
            gesture_counter = 0

        if isCam:
            # Capture frame-by-frame from camera
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture image from camera.")
                break
        else:
            # Load image from file
            frame = cv2.imread(conf_image)
            if frame is None:
                print(f"Error: Unable to load image {conf_image}")
                break

        # Flip the frame horizontally to display a mirror image
        frame = cv2.flip(frame, 1)

        # Extract landmarks and process the frame
        landmarks, hand_landmarks = extract_landmarks(frame, hands)
        overlay_frame = None

        if landmarks is not None:
            landmarks = landmarks.reshape(1, -1)

            # Perform gesture prediction using the loaded model
            prediction = model.predict(landmarks)
            predicted_label_index = np.argmax(prediction)
            if predicted_label_index in index_to_label:
                predicted_label = index_to_label[predicted_label_index]
                confidence = np.max(prediction)

                if predicted_label == "$%^* YOU!" and confidence >= CONFIDENCE_THRESHOLD:
                    if not gesture_detected:
                        gesture_counter += 1
                        gesture_detected = True
                else:
                    gesture_detected = False

                # Play sound and overlay video if "DOMAIN EXPANSION!!" gesture is detected
                if predicted_label == "DOMAIN EXPANSION!!" and confidence >= CONFIDENCE_THRESHOLD:
                    if not domain_expansion_playing:
                        domain_expansion_sound.play()
                        domain_expansion_playing = True

                    # Read the next frame of the overlay video
                    if domain_expansion_video.isOpened():
                        ret, overlay_frame = domain_expansion_video.read()
                        if not ret:
                            # Restart the video if it reaches the end
                            domain_expansion_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, overlay_frame = domain_expansion_video.read()
                        if ret:
                            video_frame_counter += 1
                else:
                    domain_expansion_playing = False
                    domain_expansion_video.set(cv2.CAP_PROP_POS_FRAMES, 0)

                if predicted_label == "GOOD JOB!" and confidence >= CONFIDENCE_THRESHOLD:
                    if not good_job_playing:
                        good_job_sound.play()
                        good_job_playing = True
                else:
                    good_job_playing = False

                visualize(frame, hand_landmarks, predicted_label, confidence, gesture_counter=gesture_counter, overlay_frame=overlay_frame)
            else:
                print(f"Warning: Predicted label index {predicted_label_index} not found in index_to_label")
                visualize(frame, hand_landmarks, gesture_counter=gesture_counter)
        else:
            # No hand detected, visualize frame with detecting message
            detecting_message = next(detecting_sequence)
            gesture_detected = False
            visualize(frame, None, detecting_message=detecting_message, gesture_counter=gesture_counter)

        # Display the processed frame
        cv2.imshow("HandGestureClassifier", frame)

        # Check for 'q' key press to exit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Release the camera and close all OpenCV windows
    if isCam:
        cap.release()
    domain_expansion_video.release()
    cv2.destroyAllWindows()

# Entry point of the script
if __name__ == '__main__':
    main()
