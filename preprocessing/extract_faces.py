import cv2
import os
from mtcnn import MTCNN

# Configuration
SOURCE_VIDEO_PATH = './data/test.mp4'  # Input video
OUTPUT_FOLDER = './data/processed_faces/'      # Where to save faces
FRAME_SKIP = 5   # Process every 5th frame to save time
IMG_SIZE = 224   # Target size for the AI model (e.g. EfficientNet)

def extract_faces(video_path, output_folder):
    # 1. Initialize the Detector
    detector = MTCNN()
    
    # 2. Open the Video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    frame_count = 0
    saved_count = 0

    print(f"Processing video: {video_path}...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # End of video

        # 3. Optimization: Skip frames
        if frame_count % FRAME_SKIP != 0:
            frame_count += 1
            continue

        # Convert BGR (OpenCV standard) to RGB (MTCNN standard)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 4. Detect Faces
        faces = detector.detect_faces(rgb_frame)

        # If faces are found
        if faces:
            # Assume the largest face is the target (in case of background faces)
            faces = sorted(faces, key=lambda x: x['box'][2] * x['box'][3], reverse=True)
            target_face = faces[0]

            x, y, width, height = target_face['box']
            
            # Fix negative coordinates (sometimes MTCNN returns negative values for edges)
            x, y = max(0, x), max(0, y)
            
            # Optional: Add padding/margin around the face (e.g., 20%)
            # This helps capture the jawline and forehead better
            margin = 0 
            x_margin = int(width * margin)
            y_margin = int(height * margin)
            
            # Calculate crop coordinates with margin
            x1 = max(0, x - x_margin)
            y1 = max(0, y - y_margin)
            x2 = min(frame.shape[1], x + width + x_margin)
            y2 = min(frame.shape[0], y + height + y_margin)

            # 5. Crop and Resize
            face_img = frame[y1:y2, x1:x2]
            
            try:
                face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
                
                # 6. Save the Frame
                filename = os.path.join(output_folder, f"frame_{frame_count}.jpg")
                cv2.imwrite(filename, face_img)
                saved_count += 1
                
            except Exception as e:
                print(f"Skipping frame {frame_count}: {e}")

        frame_count += 1

    cap.release()
    print(f"Done! Extracted {saved_count} faces to {output_folder}")

# Run the function
if __name__ == "__main__":
    extract_faces(SOURCE_VIDEO_PATH, OUTPUT_FOLDER)