import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing import image

# Configuration
INPUT_FOLDER = './data/processed_faces/'  # The folder from Step 1
OUTPUT_FILE = './data/facial_features/sample_video_features.npy' # Where to save the math

def extract_features():
    # 1. Load the Pre-trained Model (The "Teacher")
    # include_top=False: We remove the final classification layer (we don't want to classify "cat/dog")
    # pooling='avg': We want a flat vector, not a 3D box of features
    print("Loading Xception model...")
    base_model = Xception(weights='imagenet', include_top=False, pooling='avg')
    
    # 2. Prepare the list to store features
    sequence = []
    
    # Get all image files and sort them numerically so time stays in order
    # (files are named frame_0, frame_5, etc.)
    files = sorted(os.listdir(INPUT_FOLDER), key=lambda x: int(x.split('_')[1].split('.')[0]))

    print(f"Found {len(files)} images. Starting extraction...")

    for img_name in files:
        img_path = os.path.join(INPUT_FOLDER, img_name)
        
        try:
            # 3. Load and Preprocess the Image
            # Target size must match the model (299x299 for Xception, 224x224 for others)
            img = image.load_img(img_path, target_size=(299, 299)) 
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0) # Add batch dimension (1, 299, 299, 3)
            x = preprocess_input(x)       # Normalize pixel values (-1 to 1)

            # 4. Extract Features
            # This returns a vector of shape (1, 2048)
            features = base_model.predict(x, verbose=0)
            
            # Store just the vector (shape 2048)
            sequence.append(features[0])
            
        except Exception as e:
            print(f"Error processing {img_name}: {e}")

    # 5. Save the Sequence
    # The final shape will be (Number_of_Frames, 2048)
    # e.g., (50, 2048) if you had 50 frames.
    np_sequence = np.array(sequence)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    np.save(OUTPUT_FILE, np_sequence)
    print(f"Done! Saved features with shape {np_sequence.shape} to {OUTPUT_FILE}")

if __name__ == "__main__":
    extract_features()