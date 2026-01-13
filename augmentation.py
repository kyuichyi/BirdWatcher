import os
import cv2
import numpy as np
from tqdm import tqdm  # Optional: for progress bar
from imgaug.augmenters import Sequential, Fliplr, Sometimes, Affine, Multiply, Dropout, GaussianBlur, AdditiveGaussianNoise

# Base directories
image_dir = '/Users/shermanwee/Documents/Gretchen/gesture_images'
augmented_dir = '/Users/shermanwee/Documents/Gretchen/augmented_images'
os.makedirs(augmented_dir, exist_ok=True)

# Augmentation pipeline using imgaug
iaug = Sequential([
    Fliplr(0.5),  # 50% chance to flop horizontally
    Sometimes(0.2, Affine(rotate=(-45, 45))),  # 20% chance to rotate randomly between -45 and 45 degrees
    Multiply((0.8, 1.2), per_channel=0.2),  # Change brightness
    Sometimes(0.25, Dropout((0.01, 0.1), per_channel=0.5)),  # 25% chance for a 10% dropout
    Sometimes(0.25, GaussianBlur(sigma=(0, 0.5))),  # 25% chance to blur the image
    AdditiveGaussianNoise(scale=(0, 0.05 * 255))  # Add Gaussian noise
])

# Function to perform image augmentation
def augment_image(image, num_augmentations):
    augmented_images = [image]  # Start with original image

    for _ in range(num_augmentations):
        augmented_images.append(iaug(image=image))

    return augmented_images

# Number of augmentations per image
num_augmentations_per_image = 10  # Change this number as desired

# Walk through all subfolders and files in the image directory
for root, dirs, files in os.walk(image_dir):
    for file in tqdm(files, desc='Augmenting images'):
        # Full path of the current image
        image_path = os.path.join(root, file)
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Unable to load image {image_path}")
            continue
        
        # Augment the image
        augmented_images = augment_image(image, num_augmentations_per_image)
        
        # Create corresponding subfolder structure in augmented directory
        relative_path = os.path.relpath(root, image_dir)
        augmented_subdir = os.path.join(augmented_dir, relative_path)
        os.makedirs(augmented_subdir, exist_ok=True)
        
        # Save augmented images in JPEG format
        filename, _ = os.path.splitext(file)  # Ignore the original file extension
        for idx, augmented_image in enumerate(augmented_images):
            output_path = os.path.join(augmented_subdir, f'{filename}_aug{idx}.jpg')
            cv2.imwrite(output_path, augmented_image)

print("Augmentation completed successfully.")
