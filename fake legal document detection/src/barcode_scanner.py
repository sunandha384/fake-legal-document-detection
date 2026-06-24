import cv2
import numpy as np
try:
    from pyzbar import pyzbar
    PYZBAR_AVAILABLE = True
except Exception as e:
    PYZBAR_AVAILABLE = False
    print(f"Warning: pyzbar import failed ({type(e).__name__}: {e}). Barcode scanning will be disabled.")
from PIL import Image
import json
import re
from datetime import datetime
import hashlib

class BarcodeScanner:
    def __init__(self):
        self.supported_formats = ['CODE128', 'CODE39', 'EAN13', 'EAN8', 'UPC_A', 'UPC_E', 'QR_CODE']
        self.legal_document_patterns = {
            'document_id': r'^[A-Z]{2,4}\d{6,10}$',
            'case_number': r'^[A-Z]{2,3}\d{4,6}/\d{4}$',
            'barcode_sequence': r'^\d{12,14}$'
        }
        
    def scan_document(self, image_path):
        """
        Scan document for barcodes and QR codes
        """
        try:
            if not PYZBAR_AVAILABLE:
                return {"error": "Barcode scanning not available - pyzbar library missing"}
            
            image = cv2.imread(image_path)
            if image is None:
                return {"error": "Could not read image"}
            
            # Convert to grayscale for better detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Enhance contrast
            enhanced = cv2.equalizeHist(gray)
            
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
            
            # Find barcodes
            barcodes = pyzbar.decode(thresh)
            
            results = []
            for barcode in barcodes:
                barcode_data = barcode.data.decode('utf-8')
                barcode_type = barcode.type
                
                # Get barcode location
                (x, y, w, h) = barcode.rect
                
                # Validate barcode format
                validation_result = self.validate_barcode(barcode_data, barcode_type)
                
                result = {
                    'data': barcode_data,
                    'type': barcode_type,
                    'location': {'x': x, 'y': y, 'width': w, 'height': h},
                    'validation': validation_result,
                    'timestamp': datetime.now().isoformat()
                }
                
                results.append(result)
            
            return {
                'success': True,
                'barcodes': results,
                'total_count': len(results)
            }
            
        except Exception as e:
            return {"error": f"Barcode scanning failed: {str(e)}"}
    
    def validate_barcode(self, barcode_data, barcode_type):
        """
        Validate barcode data against legal document patterns
        """
        validation = {
            'is_valid_format': False,
            'is_legal_document': False,
            'pattern_match': None,
            'checksum_valid': False,
            'risk_score': 0.0
        }
        
        # Check if barcode type is supported
        if barcode_type not in self.supported_formats:
            validation['risk_score'] += 0.3
            return validation
        
        validation['is_valid_format'] = True
        
        # Check against legal document patterns
        for pattern_name, pattern in self.legal_document_patterns.items():
            if re.match(pattern, barcode_data):
                validation['is_legal_document'] = True
                validation['pattern_match'] = pattern_name
                validation['risk_score'] -= 0.2
                break
        
        # Validate checksum for numeric barcodes
        if barcode_data.isdigit() and len(barcode_data) >= 12:
            validation['checksum_valid'] = self.validate_checksum(barcode_data)
            if validation['checksum_valid']:
                validation['risk_score'] -= 0.1
            else:
                validation['risk_score'] += 0.4
        
        # Additional validations
        if len(barcode_data) < 8:
            validation['risk_score'] += 0.2
        
        # Normalize risk score
        validation['risk_score'] = max(0.0, min(1.0, validation['risk_score']))
        
        return validation
    
    def validate_checksum(self, barcode_data):
        """
        Validate checksum for numeric barcodes (simplified Luhn algorithm)
        """
        try:
            total = 0
            for i, digit in enumerate(reversed(barcode_data[:-1])):
                digit = int(digit)
                if i % 2 == 0:
                    digit *= 2
                    if digit > 9:
                        digit = digit - 9
                total += digit
            
            checksum_digit = int(barcode_data[-1])
            return (total + checksum_digit) % 10 == 0
        except:
            return False
    
    def extract_barcode_features(self, barcode_data):
        """
        Extract features from barcode for ML analysis
        """
        features = {
            'length': len(barcode_data),
            'has_letters': bool(re.search('[A-Z]', barcode_data)),
            'has_numbers': bool(re.search('\d', barcode_data)),
            'has_special_chars': bool(re.search('[^A-Z0-9]', barcode_data)),
            'digit_ratio': len(re.findall('\d', barcode_data)) / len(barcode_data) if barcode_data else 0,
            'letter_ratio': len(re.findall('[A-Z]', barcode_data)) / len(barcode_data) if barcode_data else 0,
            'entropy': self.calculate_entropy(barcode_data),
            'hash': hashlib.md5(barcode_data.encode()).hexdigest()
        }
        
        return features
    
    def calculate_entropy(self, data):
        """
        Calculate Shannon entropy of barcode data
        """
        if not data:
            return 0
        
        char_counts = {}
        for char in data:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        entropy = 0
        for count in char_counts.values():
            probability = count / len(data)
            entropy -= probability * np.log2(probability)
        
        return entropy
    
    def generate_report(self, scan_results):
        """
        Generate comprehensive barcode analysis report
        """
        if not scan_results.get('success'):
            return scan_results
        
        report = {
            'scan_summary': {
                'total_barcodes': scan_results['total_count'],
                'valid_formats': sum(1 for b in scan_results['barcodes'] if b['validation']['is_valid_format']),
                'legal_documents': sum(1 for b in scan_results['barcodes'] if b['validation']['is_legal_document']),
                'high_risk_count': sum(1 for b in scan_results['barcodes'] if b['validation']['risk_score'] > 0.6)
            },
            'risk_assessment': {
                'overall_risk': np.mean([b['validation']['risk_score'] for b in scan_results['barcodes']]) if scan_results['barcodes'] else 0.0,
                'recommendation': self.get_risk_recommendation(scan_results['barcodes'])
            },
            'detailed_barcodes': []
        }
        
        for barcode in scan_results['barcodes']:
            features = self.extract_barcode_features(barcode['data'])
            barcode['features'] = features
            report['detailed_barcodes'].append(barcode)
        
        return report
    
    def get_risk_recommendation(self, barcodes):
        """
        Get risk recommendation based on barcode analysis
        """
        if not barcodes:
            return "No barcodes found - document may be suspicious"
        
        avg_risk = np.mean([b['validation']['risk_score'] for b in barcodes])
        max_risk = max([b['validation']['risk_score'] for b in barcodes])
        
        if avg_risk < 0.2 and max_risk < 0.4:
            return "Low risk - barcodes appear authentic"
        elif avg_risk < 0.5 and max_risk < 0.7:
            return "Medium risk - some barcodes require verification"
        else:
            return "High risk - barcodes appear suspicious or fake"

# Example usage and testing
if __name__ == "__main__":
    scanner = BarcodeScanner()
    
    # Test with sample image
    test_image = "data/samples/test_document.jpg"
    result = scanner.scan_document(test_image)
    
    if result.get('success'):
        report = scanner.generate_report(result)
        print(json.dumps(report, indent=2))
    else:
        print(f"Error: {result.get('error')}")
