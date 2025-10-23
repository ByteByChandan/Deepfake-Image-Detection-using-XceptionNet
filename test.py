import os
import cv2
import random
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Try to import MTCNN, fallback to OpenCV face detection if not available
try:
    from facenet_pytorch import MTCNN
    USE_MTCNN = True
except ImportError:
    USE_MTCNN = False
    print("WARNING: facenet_pytorch not available, using OpenCV face detection instead")

# Paths
DATASET_DIR = "KaggleDeepFake"
REAL_DIR = os.path.join(DATASET_DIR, "DFD_original_sequences")
FAKE_DIR = os.path.join(DATASET_DIR, "DFD_manipulated_sequences", "DFD_manipulated_sequences")

OUTPUT_DIR = "processed_dataset"
TRAIN_SPLIT = 0.8   # 80% train, 20% test
FPS = 3             # frames per second to sample
MAX_FRAMES_PER_VIDEO = 20  # balance dataset

# Init Face detector
if USE_MTCNN:
    mtcnn = MTCNN(image_size=224, margin=20)
else:
    # Use OpenCV Haar Cascade as fallback
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def is_blurry(image, threshold=100.0):
    """Check if image is blurry using variance of Laplacian"""
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

def extract_faces_from_video(video_path, save_dir, max_frames=MAX_FRAMES_PER_VIDEO, fps=FPS):
    """Extract high-quality face crops from video"""
    video_name = Path(video_path).stem
    os.makedirs(save_dir, exist_ok=True)
    
    # Get existing face indices to know exactly which frames were processed
    existing_faces = [f for f in os.listdir(save_dir) if f.startswith(video_name) and f.endswith('.jpg')]
    existing_indices = set()
    for face_file in existing_faces:
        try:
            # Extract index from filename like "video_name_5.jpg" -> 5
            index = int(face_file.replace(video_name + '_', '').replace('.jpg', ''))
            existing_indices.add(index)
        except ValueError:
            continue
    
    if len(existing_indices) >= max_frames:
        print(f"⏭️  Skipping {video_name} (already completed: {len(existing_indices)} faces)")
        return
    
    if existing_indices:
        print(f"🔄 Resuming {video_name} (already have {len(existing_indices)} faces)")
    
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps // fps))

    frame_count = 0
    saved = len(existing_indices)

    while True:
        ret, frame = cap.read()
        if not ret or saved >= max_frames:
            break

        if frame_count % frame_interval == 0:
            if USE_MTCNN:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                
                # Detect faces with confidence scores
                boxes, probs = mtcnn.detect(img)
                
                if boxes is not None and len(boxes) > 0:
                    # Get the face with highest confidence
                    best_idx = np.argmax(probs)
                    confidence = probs[best_idx]
                    
                    # Only process high-confidence faces (>0.9)
                    if confidence > 0.9:
                        box = boxes[best_idx]
                        
                        # Skip if this face index already exists
                        if saved in existing_indices:
                            saved += 1
                            frame_count += 1
                            continue
                        
                        # Extract face crop with margin
                        x1, y1, x2, y2 = [int(b) for b in box]
                        face_crop = img.crop((x1, y1, x2, y2))
                        
                        # Check face size (minimum 64x64)
                        if face_crop.size[0] >= 64 and face_crop.size[1] >= 64:
                            # Resize to standard size
                            face_crop = face_crop.resize((224, 224))
                            
                            # Quality check (skip blurry faces)
                            if not is_blurry(face_crop):
                                save_path = os.path.join(save_dir, f"{Path(video_path).stem}_{saved}.jpg")
                                face_crop.save(save_path)
                                saved += 1
            else:
                # OpenCV face detection fallback
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                
                for (x, y, w, h) in faces:
                    # Skip if this face index already exists
                    if saved in existing_indices:
                        saved += 1
                        break
                        
                    # Extract face region with some padding
                    padding = 20
                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    y2 = min(frame.shape[0], y + h + padding)
                    
                    face_crop = frame[y1:y2, x1:x2]
                    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                    pil_face = Image.fromarray(face_rgb)
                    
                    # Resize to standard size
                    pil_face = pil_face.resize((224, 224))
                    
                    # Quality check (skip blurry faces)
                    if is_blurry(pil_face):
                        continue

                    save_path = os.path.join(save_dir, f"{Path(video_path).stem}_{saved}.jpg")
                    pil_face.save(save_path)
                    saved += 1
                    break  # Only save first detected face per frame

        frame_count += 1
    cap.release()

def process_dataset():
    # Collect video paths with labels
    real_videos = [(os.path.join(REAL_DIR, v), "real") for v in os.listdir(REAL_DIR) if v.endswith(".mp4")]
    fake_videos = [(os.path.join(FAKE_DIR, v), "fake") for v in os.listdir(FAKE_DIR) if v.endswith(".mp4")]

    all_videos = real_videos + fake_videos
    random.shuffle(all_videos)

    # Split train/test
    split_idx = int(len(all_videos) * TRAIN_SPLIT)
    train_videos = all_videos[:split_idx]
    test_videos = all_videos[split_idx:]

    # Process and save
    for split_name, video_list in [("train", train_videos), ("test", test_videos)]:
        for video_path, label in tqdm(video_list, desc=f"Processing {split_name}"):
            save_dir = os.path.join(OUTPUT_DIR, split_name, label)
            os.makedirs(save_dir, exist_ok=True)
            try:
                extract_faces_from_video(video_path, save_dir)
            except Exception as e:
                print(f"❌ Error processing {video_path}: {e}")

if __name__ == "__main__":
    # Clean previous processed dataset (commented out to resume processing)
    # if os.path.exists(OUTPUT_DIR):
    #     shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    process_dataset()
    print("✅ Preprocessing done! Data saved to:", OUTPUT_DIR)
