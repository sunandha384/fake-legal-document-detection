import cv2
import numpy as np
from ultralytics import YOLO
import torch
from PIL import Image
import json
from datetime import datetime
import os
import pickle

class StampDetector:
    def __init__(self, model_path=None):
        """
        Initialize stamp detector with YOLO model
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained model or create a simple one
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            # Use YOLOv8n for stamp detection
            self.model = YOLO('yolov8n.pt')
            self.model.to(self.device)
        
        # Stamp classes for legal documents
        self.stamp_classes = {
            0: 'official_seal',
            1: 'notary_stamp', 
            2: 'court_stamp',
            3: 'government_seal',
            4: 'company_seal',
            5: 'signature_stamp',
            6: 'date_stamp',
            7: 'fake_stamp'
        }
        
        # Color ranges for different stamp types
        self.color_ranges = {
            'red': ((0, 50, 50), (10, 255, 255)),
            'blue': ((100, 50, 50), (130, 255, 255)),
            'black': ((0, 0, 0), (180, 255, 50)),
            'purple': ((130, 50, 50), (170, 255, 255))
        }
        
    def preprocess_image(self, image_path):
        """
        Preprocess image for better stamp detection
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                return None, "Could not read image"
            
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Enhance image
            enhanced = self.enhance_image(image_rgb)
            
            return enhanced, None
            
        except Exception as e:
            return None, f"Image preprocessing failed: {str(e)}"
    
    def enhance_image(self, image):
        """
        Enhance image for better stamp detection
        """
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Increase saturation for better color detection
        hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.5)
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Apply bilateral filter for noise reduction
        enhanced = cv2.bilateralFilter(enhanced, 15, 80, 80)
        
        return enhanced
    
    def detect_stamps_yolo(self, image):
        """
        Detect stamps using YOLO model
        """
        try:
            # Run inference
            results = self.model(image, conf=0.5, iou=0.45)
            
            stamps = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Get stamp class name
                        class_name = self.stamp_classes.get(class_id, 'unknown')
                        
                        stamp_info = {
                            'bbox': {
                                'x1': int(x1),
                                'y1': int(y1), 
                                'x2': int(x2),
                                'y2': int(y2)
                            },
                            'confidence': float(confidence),
                            'class_id': class_id,
                            'class_name': class_name,
                            'center': {
                                'x': int((x1 + x2) / 2),
                                'y': int((y1 + y2) / 2)
                            }
                        }
                        
                        stamps.append(stamp_info)
            
            return stamps
            
        except Exception as e:
            print(f"YOLO detection failed: {str(e)}")
            return []
    
    def detect_stamps_traditional(self, image):
        """
        Traditional CV-based stamp detection as fallback
        """
        try:
            # Convert to HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            detected_stamps = []
            
            # Detect different colored stamps
            for color_name, (lower, upper) in self.color_ranges.items():
                # Create color mask
                mask = cv2.inRange(hsv, lower, upper)
                
                # Find contours
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    # Filter by area and shape
                    area = cv2.contourArea(contour)
                    if area < 500:  # Too small
                        continue
                    
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Check aspect ratio (stamps are usually somewhat circular/square)
                    aspect_ratio = w / h
                    if 0.5 < aspect_ratio < 2.0:  # Reasonable aspect ratio
                        # Check circularity
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter == 0:
                            continue
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        
                        stamp_info = {
                            'bbox': {
                                'x1': x,
                                'y1': y,
                                'x2': x + w,
                                'y2': y + h
                            },
                            'confidence': min(1.0, circularity),
                            'class_name': f'{color_name}_stamp',
                            'color': color_name,
                            'area': area,
                            'circularity': circularity,
                            'center': {
                                'x': x + w // 2,
                                'y': y + h // 2
                            }
                        }
                        
                        detected_stamps.append(stamp_info)
            
            return detected_stamps
            
        except Exception as e:
            print(f"Traditional detection failed: {str(e)}")
            return []
    
    def analyze_stamp_features(self, image, stamp_info):
        """
        Analyze features of detected stamp
        """
        try:
            x1, y1, x2, y2 = stamp_info['bbox']['x1'], stamp_info['bbox']['y1'], stamp_info['bbox']['x2'], stamp_info['bbox']['y2']
            
            # Extract stamp region
            stamp_region = image[y1:y2, x1:x2]
            
            if stamp_region.size == 0:
                return stamp_info
            
            # Analyze color distribution
            hsv = cv2.cvtColor(stamp_region, cv2.COLOR_RGB2HSV)
            
            # Calculate color histogram
            hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
            hist_s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
            hist_v = cv2.calcHist([hsv], [2], None, [256], [0, 256])
            
            # Dominant color analysis
            dominant_hue = np.argmax(hist_h)
            dominant_saturation = np.argmax(hist_s)
            
            # Texture analysis
            gray = cv2.cvtColor(stamp_region, cv2.COLOR_RGB2GRAY)
            
            # Calculate texture features
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Edge density
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Add features to stamp info
            stamp_info['features'] = {
                'dominant_hue': int(dominant_hue),
                'dominant_saturation': int(dominant_saturation),
                'texture_variance': float(laplacian_var),
                'edge_density': float(edge_density),
                'area': (x2 - x1) * (y2 - y1),
                'aspect_ratio': (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 0
            }
            
            return stamp_info
            
        except Exception as e:
            print(f"Feature analysis failed: {str(e)}")
            return stamp_info
    
    def validate_stamp_authenticity(self, stamp_info):
        """
        Validate stamp authenticity based on features
        """
        if 'features' not in stamp_info:
            return {
                'is_authentic': False,
                'confidence': 0.0,
                'reason': 'No features available for validation'
            }
        
        features = stamp_info['features']
        confidence = 0.0
        reasons = []
        
        # Check confidence from detection
        detection_confidence = stamp_info.get('confidence', 0.0)
        confidence += detection_confidence * 0.3
        
        # Color analysis
        if 0 <= features['dominant_hue'] <= 10:  # Red range for official stamps
            confidence += 0.2
            reasons.append('Red color detected (official)')
        elif 100 <= features['dominant_hue'] <= 130:  # Blue range
            confidence += 0.15
            reasons.append('Blue color detected')
        
        # Texture analysis
        if features['texture_variance'] > 100:
            confidence += 0.15
            reasons.append('Good texture variation')
        
        # Edge density
        if 0.05 < features['edge_density'] < 0.3:
            confidence += 0.15
            reasons.append('Appropriate edge density')
        
        # Aspect ratio
        if 0.7 < features['aspect_ratio'] < 1.3:
            confidence += 0.1
            reasons.append('Good aspect ratio')
        
        # Area check
        if 1000 < features['area'] < 50000:
            confidence += 0.1
            reasons.append('Appropriate size')
        
        is_authentic = confidence > 0.6
        
        return {
            'is_authentic': is_authentic,
            'confidence': min(1.0, confidence),
            'reasons': reasons,
            'risk_score': 1.0 - confidence
        }
    
    def detect_stamps(self, image_path):
        """
        Main method to detect stamps in document
        """
        try:
            # Preprocess image
            image, error = self.preprocess_image(image_path)
            if error:
                return {'error': error}
            
            # Detect stamps using YOLO
            yolo_stamps = self.detect_stamps_yolo(image)
            
            # Fallback to traditional detection if no stamps found
            if not yolo_stamps:
                traditional_stamps = self.detect_stamps_traditional(image)
                detected_stamps = traditional_stamps
            else:
                detected_stamps = yolo_stamps
            
            # Analyze features for each stamp
            for i, stamp in enumerate(detected_stamps):
                detected_stamps[i] = self.analyze_stamp_features(image, stamp)
                detected_stamps[i]['validation'] = self.validate_stamp_authenticity(detected_stamps[i])
            
            # Generate overall assessment
            overall_assessment = self.generate_overall_assessment(detected_stamps)
            
            return {
                'success': True,
                'stamps': detected_stamps,
                'total_count': len(detected_stamps),
                'assessment': overall_assessment,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {'error': f'Stamp detection failed: {str(e)}'}
    
    def generate_overall_assessment(self, stamps):
        """
        Generate overall assessment of document stamps
        """
        if not stamps:
            return {
                'overall_risk': 0.8,
                'recommendation': 'No stamps detected - document may be suspicious',
                'authentic_count': 0,
                'suspicious_count': 0
            }
        
        authentic_count = sum(1 for s in stamps if s['validation']['is_authentic'])
        suspicious_count = len(stamps) - authentic_count
        
        avg_confidence = np.mean([s['validation']['confidence'] for s in stamps])
        overall_risk = 1.0 - avg_confidence
        
        if authentic_count == len(stamps) and avg_confidence > 0.8:
            recommendation = 'All stamps appear authentic'
        elif authentic_count > suspicious_count:
            recommendation = 'Most stamps appear authentic, but verification recommended'
        else:
            recommendation = 'Multiple suspicious stamps detected - manual verification required'
        
        return {
            'overall_risk': overall_risk,
            'recommendation': recommendation,
            'authentic_count': authentic_count,
            'suspicious_count': suspicious_count,
            'average_confidence': avg_confidence
        }

# Example usage
if __name__ == "__main__":
    detector = StampDetector()
    
    # Test with sample image
    test_image = "data/samples/test_document.jpg"
    result = detector.detect_stamps(test_image)
    
    if result.get('success'):
        print(json.dumps(result, indent=2))
    else:
        print(f"Error: {result.get('error')}")
