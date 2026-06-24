import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import json
from datetime import datetime
import os
from PIL import Image, ImageStat
import pytesseract
from barcode_scanner import BarcodeScanner
from stamp_detector import StampDetector

class DocumentAnalyzer:
    def __init__(self):
        self.barcode_scanner = BarcodeScanner()
        self.stamp_detector = StampDetector()
        
        # Initialize ML models
        self.document_classifier = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Feature extractors
        self.feature_weights = {
            'barcode_features': 0.3,
            'stamp_features': 0.25,
            'text_features': 0.2,
            'layout_features': 0.15,
            'image_features': 0.1
        }
        
        # Load or train models
        self.load_models()
    
    def load_models(self):
        """
        Load pre-trained models or train new ones
        """
        model_path = "models/document_classifier.pkl"
        scaler_path = "models/scaler.pkl"
        encoder_path = "models/label_encoder.pkl"
        
        try:
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.document_classifier = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                with open(encoder_path, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                print("Models loaded successfully")
            else:
                print("No pre-trained models found, will train on first use")
        except Exception as e:
            print(f"Error loading models: {str(e)}")
    
    def extract_document_features(self, image_path):
        """
        Extract comprehensive features from document
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                return None, "Could not read image"
            
            features = {}
            
            # 1. Barcode features
            barcode_result = self.barcode_scanner.scan_document(image_path)
            if barcode_result.get('success'):
                features['barcode_features'] = self.extract_barcode_analysis_features(barcode_result)
            else:
                features['barcode_features'] = self.get_default_barcode_features()
            
            # 2. Stamp features
            stamp_result = self.stamp_detector.detect_stamps(image_path)
            if stamp_result.get('success'):
                features['stamp_features'] = self.extract_stamp_analysis_features(stamp_result)
            else:
                features['stamp_features'] = self.get_default_stamp_features()
            
            # 3. Text features
            features['text_features'] = self.extract_text_features(image)
            
            # 4. Layout features
            features['layout_features'] = self.extract_layout_features(image)
            
            # 5. Image quality features
            features['image_features'] = self.extract_image_quality_features(image)
            
            return features, None
            
        except Exception as e:
            return None, f"Feature extraction failed: {str(e)}"
    
    def extract_barcode_analysis_features(self, barcode_result):
        """
        Extract features from barcode analysis
        """
        barcodes = barcode_result.get('barcodes', [])
        
        if not barcodes:
            return self.get_default_barcode_features()
        
        features = {
            'barcode_count': len(barcodes),
            'valid_barcode_count': sum(1 for b in barcodes if b['validation']['is_valid_format']),
            'legal_document_count': sum(1 for b in barcodes if b['validation']['is_legal_document']),
            'avg_risk_score': np.mean([b['validation']['risk_score'] for b in barcodes]),
            'max_risk_score': max([b['validation']['risk_score'] for b in barcodes]),
            'has_checksum_valid': sum(1 for b in barcodes if b['validation']['checksum_valid']),
            'unique_types': len(set(b['type'] for b in barcodes)),
            'avg_barcode_length': np.mean([len(b['data']) for b in barcodes]) if barcodes else 0
        }
        
        # Add pattern matches
        pattern_matches = {}
        for barcode in barcodes:
            pattern = barcode['validation'].get('pattern_match', 'none')
            pattern_matches[pattern] = pattern_matches.get(pattern, 0) + 1
        
        features.update({f'pattern_{k}': v for k, v in pattern_matches.items()})
        
        return features
    
    def extract_stamp_analysis_features(self, stamp_result):
        """
        Extract features from stamp analysis
        """
        stamps = stamp_result.get('stamps', [])
        
        if not stamps:
            return self.get_default_stamp_features()
        
        features = {
            'stamp_count': len(stamps),
            'authentic_count': sum(1 for s in stamps if s['validation']['is_authentic']),
            'suspicious_count': sum(1 for s in stamps if not s['validation']['is_authentic']),
            'avg_confidence': np.mean([s['validation']['confidence'] for s in stamps]),
            'max_confidence': max([s['validation']['confidence'] for s in stamps]),
            'overall_risk': stamp_result['assessment']['overall_risk']
        }
        
        # Stamp type distribution
        stamp_types = {}
        for stamp in stamps:
            stamp_type = stamp.get('class_name', 'unknown')
            stamp_types[stamp_type] = stamp_types.get(stamp_type, 0) + 1
        
        features.update({f'stamp_type_{k}': v for k, v in stamp_types.items()})
        
        # Average features
        if stamps:
            avg_features = {}
            feature_keys = ['dominant_hue', 'dominant_saturation', 'texture_variance', 'edge_density', 'area']
            
            for key in feature_keys:
                values = [s.get('features', {}).get(key, 0) for s in stamps if s.get('features')]
                if values:
                    avg_features[f'avg_{key}'] = np.mean(values)
                    avg_features[f'std_{key}'] = np.std(values)
            
            features.update(avg_features)
        
        return features
    
    def extract_text_features(self, image):
        """
        Extract text-based features using OCR
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # OCR text extraction
            text = pytesseract.image_to_string(gray, lang='eng')
            
            # Text features
            features = {
                'text_length': len(text),
                'word_count': len(text.split()),
                'line_count': len(text.split('\n')),
                'has_legal_terms': self.check_legal_terms(text),
                'has_dates': bool(pytesseract.image_to_data(gray, config='--psm 6', output_type=pytesseract.Output.DICT)),
                'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
                'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if text else 0,
                'special_char_ratio': sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text) if text else 0
            }
            
            return features
            
        except Exception as e:
            print(f"Text extraction failed: {str(e)}")
            return self.get_default_text_features()
    
    def extract_layout_features(self, image):
        """
        Extract layout and structural features
        """
        try:
            height, width = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Edge detection for layout analysis
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter significant contours
            significant_contours = [c for c in contours if cv2.contourArea(c) > 100]
            
            features = {
                'aspect_ratio': width / height,
                'contour_count': len(significant_contours),
                'avg_contour_area': np.mean([cv2.contourArea(c) for c in significant_contours]) if significant_contours else 0,
                'max_contour_area': max([cv2.contourArea(c) for c in significant_contours]) if significant_contours else 0,
                'edge_density': np.sum(edges > 0) / edges.size,
                'symmetry_score': self.calculate_symmetry(gray),
                'has_header_footer': self.detect_header_footer(gray)
            }
            
            return features
            
        except Exception as e:
            print(f"Layout extraction failed: {str(e)}")
            return self.get_default_layout_features()
    
    def extract_image_quality_features(self, image):
        """
        Extract image quality features
        """
        try:
            # Convert to different color spaces
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Quality metrics
            features = {
                'resolution': image.shape[0] * image.shape[1],
                'brightness': np.mean(gray),
                'contrast': np.std(gray),
                'sharpness': cv2.Laplacian(gray, cv2.CV_64F).var(),
                'noise_level': self.estimate_noise(gray),
                'color_variety': len(np.unique(image.reshape(-1, 3), axis=0)),
                'saturation_avg': np.mean(hsv[:, :, 1]),
                'hue_variety': len(np.unique(hsv[:, :, 0]))
            }
            
            return features
            
        except Exception as e:
            print(f"Quality extraction failed: {str(e)}")
            return self.get_default_image_features()
    
    def check_legal_terms(self, text):
        """
        Check for legal document terms
        """
        legal_terms = [
            'court', 'legal', 'document', 'agreement', 'contract', 'notary',
            'attorney', 'law', 'judge', 'plaintiff', 'defendant', 'evidence',
            'testimony', 'verdict', 'sentence', 'prosecution', 'defense'
        ]
        
        text_lower = text.lower()
        found_terms = [term for term in legal_terms if term in text_lower]
        
        return len(found_terms)
    
    def calculate_symmetry(self, gray_image):
        """
        Calculate image symmetry score
        """
        try:
            height, width = gray_image.shape
            
            # Vertical symmetry
            left_half = gray_image[:, :width//2]
            right_half = cv2.flip(gray_image[:, width//2:], 1)
            
            if left_half.shape != right_half.shape:
                return 0.0
            
            # Calculate similarity
            diff = cv2.absdiff(left_half, right_half)
            similarity = 1.0 - (np.mean(diff) / 255.0)
            
            return similarity
            
        except:
            return 0.0
    
    def detect_header_footer(self, gray_image):
        """
        Detect if document has header/footer
        """
        try:
            height, width = gray_image.shape
            
            # Check top 10% and bottom 10%
            header_region = gray_image[:height//10, :]
            footer_region = gray_image[-height//10:, :]
            
            # Calculate edge density in these regions
            header_edges = cv2.Canny(header_region, 50, 150)
            footer_edges = cv2.Canny(footer_region, 50, 150)
            
            header_density = np.sum(header_edges > 0) / header_edges.size
            footer_density = np.sum(footer_edges > 0) / footer_edges.size
            
            # Consider header/footer present if edge density is significant
            has_header = header_density > 0.05
            has_footer = footer_density > 0.05
            
            return int(has_header) + int(has_footer)
            
        except:
            return 0
    
    def estimate_noise(self, gray_image):
        """
        Estimate noise level in image
        """
        try:
            # Use Laplacian to estimate noise
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            noise = np.var(laplacian)
            return noise
        except:
            return 0.0
    
    def get_default_barcode_features(self):
        """Default barcode features when none detected"""
        return {
            'barcode_count': 0,
            'valid_barcode_count': 0,
            'legal_document_count': 0,
            'avg_risk_score': 1.0,
            'max_risk_score': 1.0,
            'has_checksum_valid': 0,
            'unique_types': 0,
            'avg_barcode_length': 0
        }
    
    def get_default_stamp_features(self):
        """Default stamp features when none detected"""
        return {
            'stamp_count': 0,
            'authentic_count': 0,
            'suspicious_count': 0,
            'avg_confidence': 0.0,
            'max_confidence': 0.0,
            'overall_risk': 1.0
        }
    
    def get_default_text_features(self):
        """Default text features when OCR fails"""
        return {
            'text_length': 0,
            'word_count': 0,
            'line_count': 0,
            'has_legal_terms': 0,
            'has_dates': 0,
            'uppercase_ratio': 0.0,
            'digit_ratio': 0.0,
            'special_char_ratio': 0.0
        }
    
    def get_default_layout_features(self):
        """Default layout features"""
        return {
            'aspect_ratio': 1.0,
            'contour_count': 0,
            'avg_contour_area': 0.0,
            'max_contour_area': 0.0,
            'edge_density': 0.0,
            'symmetry_score': 0.0,
            'has_header_footer': 0
        }
    
    def get_default_image_features(self):
        """Default image quality features"""
        return {
            'resolution': 0,
            'brightness': 128.0,
            'contrast': 50.0,
            'sharpness': 100.0,
            'noise_level': 50.0,
            'color_variety': 1000,
            'saturation_avg': 128.0,
            'hue_variety': 180
        }
    
    def combine_features(self, features_dict):
        """
        Combine all features into a single feature vector
        """
        combined_features = []
        
        for feature_type, features in features_dict.items():
            if features:
                weight = self.feature_weights.get(feature_type, 0.2)
                for value in features.values():
                    if isinstance(value, (int, float)):
                        combined_features.append(value * weight)
        
        return np.array(combined_features)
    
    def predict_document_authenticity(self, image_path):
        """
        Predict if document is authentic or fake
        """
        try:
            # Extract features
            features, error = self.extract_document_features(image_path)
            if error:
                return {'error': error}
            
            # Combine features
            feature_vector = self.combine_features(features)
            
            # If no trained model, use rule-based classification
            if self.document_classifier is None:
                return self.rule_based_classification(features)
            
            # ML prediction
            try:
                # Scale features
                feature_vector_scaled = self.scaler.transform([feature_vector])
                
                # Predict
                prediction = self.document_classifier.predict(feature_vector_scaled)[0]
                probabilities = self.document_classifier.predict_proba(feature_vector_scaled)[0]
                
                # Get class labels
                if hasattr(self.label_encoder, 'classes_'):
                    classes = self.label_encoder.classes_
                    predicted_class = classes[prediction]
                    confidence = max(probabilities)
                else:
                    predicted_class = 'authentic' if prediction == 1 else 'fake'
                    confidence = max(probabilities)
                
                return {
                    'prediction': predicted_class,
                    'confidence': float(confidence),
                    'probabilities': {
                        'authentic': float(probabilities[0]) if len(probabilities) > 0 else 0.0,
                        'fake': float(probabilities[1]) if len(probabilities) > 1 else 0.0
                    },
                    'features': features,
                    'method': 'machine_learning'
                }
                
            except Exception as e:
                print(f"ML prediction failed: {str(e)}")
                return self.rule_based_classification(features)
                
        except Exception as e:
            return {'error': f'Prediction failed: {str(e)}'}
    
    def rule_based_classification(self, features):
        """
        Rule-based classification as fallback
        """
        risk_score = 0.0
        
        # Barcode risk assessment
        barcode_features = features.get('barcode_features', {})
        if barcode_features.get('barcode_count', 0) == 0:
            risk_score += 0.3
        else:
            risk_score += barcode_features.get('avg_risk_score', 0.0) * 0.3
        
        # Stamp risk assessment
        stamp_features = features.get('stamp_features', {})
        if stamp_features.get('stamp_count', 0) == 0:
            risk_score += 0.25
        else:
            risk_score += stamp_features.get('overall_risk', 0.0) * 0.25
        
        # Text risk assessment
        text_features = features.get('text_features', {})
        if text_features.get('has_legal_terms', 0) < 3:
            risk_score += 0.2
        
        # Image quality risk
        image_features = features.get('image_features', {})
        if image_features.get('sharpness', 100) < 50:
            risk_score += 0.15
        
        # Layout risk
        layout_features = features.get('layout_features', {})
        if layout_features.get('symmetry_score', 0) < 0.3:
            risk_score += 0.1
        
        # Determine prediction
        if risk_score < 0.4:
            prediction = 'authentic'
            confidence = 1.0 - risk_score
        elif risk_score < 0.7:
            prediction = 'suspicious'
            confidence = 0.6
        else:
            prediction = 'fake'
            confidence = risk_score
        
        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'risk_score': float(risk_score),
            'features': features,
            'method': 'rule_based'
        }
    
    def train_model(self, training_data_path):
        """
        Train the document classifier
        """
        try:
            # This would load training data and train the model
            # For now, create a simple model as placeholder
            
            print("Training model...")
            
            # Create sample training data
            n_samples = 100
            n_features = 50
            
            # Generate synthetic features
            X = np.random.randn(n_samples, n_features)
            y = np.random.choice(['authentic', 'fake'], n_samples)
            
            # Encode labels
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            self.document_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            self.document_classifier.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_score = self.document_classifier.score(X_train_scaled, y_train)
            test_score = self.document_classifier.score(X_test_scaled, y_test)
            
            print(f"Training accuracy: {train_score:.3f}")
            print(f"Test accuracy: {test_score:.3f}")
            
            # Save models
            self.save_models()
            
            return True
            
        except Exception as e:
            print(f"Training failed: {str(e)}")
            return False
    
    def save_models(self):
        """
        Save trained models
        """
        try:
            os.makedirs('models', exist_ok=True)
            
            with open('models/document_classifier.pkl', 'wb') as f:
                pickle.dump(self.document_classifier, f)
            
            with open('models/scaler.pkl', 'wb') as f:
                pickle.dump(self.scaler, f)
            
            with open('models/label_encoder.pkl', 'wb') as f:
                pickle.dump(self.label_encoder, f)
            
            print("Models saved successfully")
            
        except Exception as e:
            print(f"Error saving models: {str(e)}")

# Example usage
if __name__ == "__main__":
    analyzer = DocumentAnalyzer()
    
    # Test with sample image
    test_image = "data/samples/test_document.jpg"
    result = analyzer.predict_document_authenticity(test_image)
    
    print(json.dumps(result, indent=2))
