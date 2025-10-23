import os
import torch
import numpy as np
from PIL import Image
import cv2
from facenet_pytorch import MTCNN
from torchvision import transforms
import timm
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from collections import deque

class DeepFakeDetector(nn.Module):
    def __init__(self, model_name='xception', num_classes=2):
        super(DeepFakeDetector, self).__init__()
        self.model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        
    def forward(self, x):
        return self.model(x)

class VideoDeepFakeDetector:
    def __init__(self, model_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = self._load_model(model_path)
        self.face_detector = MTCNN(keep_all=True, device=device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.frame_buffer = deque(maxlen=30)  # Store predictions for temporal smoothing
        
    def _load_model(self, model_path):
        model = DeepFakeDetector()
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        return model
    
    def extract_faces(self, frame):
        """Extract faces from a frame using MTCNN"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, _ = self.face_detector.detect(frame_rgb)
        faces = []
        
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                # Ensure the box is within frame boundaries
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w-1, x2), min(h-1, y2)
                
                if x2 > x1 and y2 > y1:  # Only process valid boxes
                    face = frame[y1:y2, x1:x2]
                    faces.append((face, (x1, y1, x2, y2)))
        
        return faces
    
    def preprocess_face(self, face_img):
        """Preprocess face image for model input"""
        # Convert BGR to RGB
        face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        # Convert to PIL Image
        pil_img = Image.fromarray(face_img_rgb)
        # Apply transformations
        tensor_img = self.transform(pil_img)
        return tensor_img.unsqueeze(0).to(self.device)  # Add batch dimension
    
    def predict_frame(self, frame):
        """Predict if a single frame contains a deepfake"""
        faces = self.extract_faces(frame)
        
        if not faces:
            return None, frame
        
        # Process all faces in the frame
        all_probs = []
        processed_frame = frame.copy()
        
        for face_img, (x1, y1, x2, y2) in faces:
            # Preprocess face
            face_tensor = self.preprocess_face(face_img)
            
            # Get prediction
            with torch.no_grad():
                output = self.model(face_tensor)
                probs = F.softmax(output, dim=1)
                fake_prob = probs[0][1].item()  # Probability of being fake
                all_probs.append(fake_prob)
            
            # Draw bounding box and probability
            color = (0, 0, 255) if fake_prob > 0.5 else (0, 255, 0)
            label = f'Fake: {fake_prob:.2f}'
            
            # Draw rectangle and text
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(processed_frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Return average probability across all faces and the processed frame
        avg_prob = sum(all_probs) / len(all_probs) if all_probs else 0.0
        return avg_prob, processed_frame
    
    def process_video(self, video_path, output_path=None, fps=3):
        """Process a video file and return deepfake prediction"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = max(1, int(frame_rate / fps))  # Process every nth frame
        
        # Setup video writer if output path is provided
        writer = None
        if output_path:
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        frame_probs = []
        
        # Process frames
        for frame_idx in tqdm(range(0, total_frames, frame_interval), desc="Processing video"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process frame
            prob, processed_frame = self.predict_frame(frame)
            frame_probs.append(prob if prob is not None else 0.0)
            
            # Write frame to output video
            if writer is not None:
                writer.write(processed_frame)
        
        # Release resources
        cap.release()
        if writer is not None:
            writer.release()
        
        # Calculate final prediction using temporal smoothing
        if frame_probs:
            # Apply temporal smoothing using a moving average
            smoothed_probs = np.convolve(frame_probs, np.ones(5)/5, mode='valid')
            avg_prob = float(np.mean(smoothed_probs)) if len(smoothed_probs) > 0 else 0.0
            
            # Determine final prediction
            is_fake = avg_prob > 0.5
            confidence = avg_prob if is_fake else (1 - avg_prob)
            
            result = {
                'is_fake': is_fake,
                'confidence': confidence,
                'avg_probability': avg_prob,
                'processed_frames': len(frame_probs),
                'output_video': output_path if output_path else None
            }
            
            return result
        
        return {'error': 'No faces detected in the video'}

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='DeepFake Video Detection')
    parser.add_argument('--video', type=str, required=True, help='Path to input video file')
    parser.add_argument('--output', type=str, default=None, help='Path to save processed video (optional)')
    parser.add_argument('--model', type=str, default='best_model.pth', 
                        help='Path to trained model weights (default: best_model.pth)')
    parser.add_argument('--fps', type=int, default=3, 
                        help='Frames per second to process (default: 3)')
    
    args = parser.parse_args()
    
    # Initialize detector
    print("Initializing DeepFake detector...")
    detector = VideoDeepFakeDetector(args.model)
    
    # Process video
    print(f"\nProcessing video: {args.video}")
    result = detector.process_video(args.video, args.output, args.fps)
    
    # Print results
    print("\nDetection Results:")
    print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Average Probability: {result['avg_probability']:.4f}")
    print(f"Processed Frames: {result['processed_frames']}")
    
    if 'output_video' in result and result['output_video']:
        print(f"\nProcessed video saved to: {result['output_video']}")

if __name__ == '__main__':
    main()
