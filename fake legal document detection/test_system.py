#!/usr/bin/env python3
"""
Test script for the Fake Legal Document Detection System
"""

import os
import sys
import json
import unittest
from datetime import datetime
import tempfile
import shutil
import cv2
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from barcode_scanner import BarcodeScanner
from stamp_detector import StampDetector
from document_analyzer import DocumentAnalyzer
from database_manager import DatabaseManager
from utils import FileUtils, ValidationUtils, ReportGenerator

class TestBarcodeScanner(unittest.TestCase):
    """Test barcode scanning functionality"""
    
    def setUp(self):
        self.scanner = BarcodeScanner()
    
    def test_barcode_validation(self):
        """Test barcode validation"""
        # Test valid barcode
        result = self.scanner.validate_barcode("US12345678", "CODE128")
        self.assertIn('is_valid_format', result)
        self.assertIn('risk_score', result)
        
        # Test invalid barcode
        result = self.scanner.validate_barcode("invalid", "UNKNOWN")
        self.assertEqual(result['risk_score'], 0.3)  # Unsupported format penalty
    
    def test_checksum_validation(self):
        """Test checksum validation"""
        # Test valid checksum (simplified)
        result = self.scanner.validate_checksum("123456789012")
        self.assertIsInstance(result, bool)
        
        # Test invalid input
        result = self.scanner.validate_checksum("invalid")
        self.assertFalse(result)
    
    def test_feature_extraction(self):
        """Test barcode feature extraction"""
        features = self.scanner.extract_barcode_features("US12345678")
        self.assertIn('length', features)
        self.assertIn('has_letters', features)
        self.assertIn('has_numbers', features)
        self.assertEqual(features['length'], 10)

class TestStampDetector(unittest.TestCase):
    """Test stamp detection functionality"""
    
    def setUp(self):
        self.detector = StampDetector()
    
    def test_color_ranges(self):
        """Test color range definitions"""
        self.assertIn('red', self.detector.color_ranges)
        self.assertIn('blue', self.detector.color_ranges)
        self.assertIn('black', self.detector.color_ranges)
        
        # Check color range format
        for color, (lower, upper) in self.detector.color_ranges.items():
            self.assertEqual(len(lower), 3)
            self.assertEqual(len(upper), 3)
    
    def test_stamp_classes(self):
        """Test stamp class definitions"""
        self.assertIn(0, self.detector.stamp_classes)
        self.assertEqual(self.detector.stamp_classes[0], 'official_seal')
    
    def test_authenticity_validation(self):
        """Test stamp authenticity validation"""
        # Create mock stamp info
        stamp_info = {
            'features': {
                'dominant_hue': 5,  # Red
                'texture_variance': 150,
                'edge_density': 0.1,
                'area': 5000,
                'aspect_ratio': 1.0
            },
            'confidence': 0.8
        }
        
        validation = self.detector.validate_stamp_authenticity(stamp_info)
        self.assertIn('is_authentic', validation)
        self.assertIn('confidence', validation)
        self.assertIn('risk_score', validation)

class TestDocumentAnalyzer(unittest.TestCase):
    """Test document analysis functionality"""
    
    def setUp(self):
        self.analyzer = DocumentAnalyzer()
    
    def test_feature_combination(self):
        """Test feature combination"""
        features = {
            'barcode_features': {'barcode_count': 2, 'avg_risk_score': 0.1},
            'stamp_features': {'stamp_count': 1, 'avg_confidence': 0.8},
            'text_features': {'word_count': 100, 'has_legal_terms': 5},
            'layout_features': {'aspect_ratio': 1.5, 'edge_density': 0.2},
            'image_features': {'resolution': 1000000, 'sharpness': 200}
        }
        
        combined = self.analyzer.combine_features(features)
        self.assertIsInstance(combined, np.ndarray)
        self.assertGreater(len(combined), 0)
    
    def test_rule_based_classification(self):
        """Test rule-based classification"""
        features = {
            'barcode_features': {'barcode_count': 2, 'avg_risk_score': 0.1},
            'stamp_features': {'stamp_count': 1, 'overall_risk': 0.2},
            'text_features': {'has_legal_terms': 5},
            'image_features': {'sharpness': 200},
            'layout_features': {'symmetry_score': 0.8}
        }
        
        result = self.analyzer.rule_based_classification(features)
        self.assertIn('prediction', result)
        self.assertIn('confidence', result)
        self.assertIn('risk_score', result)
        self.assertEqual(result['method'], 'rule_based')

class TestUtils(unittest.TestCase):
    """Test utility functions"""
    
    def test_file_validation(self):
        """Test file validation"""
        # Test valid file extension
        is_valid, message = ValidationUtils.validate_file_upload(None)
        self.assertFalse(is_valid)
        self.assertIn('No file selected', message)
    
    def test_image_quality_validation(self):
        """Test image quality validation"""
        # Test with None image
        is_valid, message = ValidationUtils.validate_image_quality(None)
        self.assertFalse(is_valid)
        self.assertIn('Invalid image', message)
    
    def test_report_generation(self):
        """Test report generation"""
        analysis_results = {
            'prediction': 'authentic',
            'confidence': 0.85,
            'features': {
                'barcode_features': {'barcode_count': 2},
                'stamp_features': {'stamp_count': 1}
            }
        }
        
        document_info = {
            'document_id': 'test_001',
            'original_filename': 'test.pdf'
        }
        
        report = ReportGenerator.generate_analysis_report(analysis_results, document_info)
        self.assertIn('document_info', report)
        self.assertIn('analysis_timestamp', report)
        self.assertIn('summary', report)
        self.assertEqual(report['summary']['overall_prediction'], 'authentic')

class TestDatabaseManager(unittest.TestCase):
    """Test database functionality"""
    
    def setUp(self):
        # Use in-memory database for testing
        self.db = DatabaseManager('mongodb://localhost:27017/', 'test_legal_docs_db')
    
    def test_connection(self):
        """Test database connection"""
        # This test will fail if MongoDB is not running
        if self.db.is_connected():
            self.assertIsNotNone(self.db.client)
            self.assertIsNotNone(self.db.db)
        else:
            print("MongoDB not available for testing")
    
    def test_risk_level_calculation(self):
        """Test risk level calculation"""
        # Test authentic document
        analysis = {'prediction': 'authentic', 'confidence': 0.9}
        risk_level = self.db._calculate_risk_level(analysis)
        self.assertEqual(risk_level, 'low')
        
        # Test fake document
        analysis = {'prediction': 'fake', 'confidence': 0.8}
        risk_level = self.db._calculate_risk_level(analysis)
        self.assertEqual(risk_level, 'critical')

def create_test_image():
    """Create a test image for testing"""
    import numpy as np
    import cv2
    
    # Create a simple test image
    image = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Add some text-like patterns
    cv2.putText(image, "LEGAL DOCUMENT", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(image, "Case No: US123456", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Add a barcode-like pattern
    barcode_x, barcode_y = 400, 50
    for i in range(20):
        if i % 2 == 0:
            cv2.rectangle(image, (barcode_x + i*10, barcode_y), (barcode_x + i*10 + 5, barcode_y + 80), (0, 0, 0), -1)
    
    # Add a stamp-like circle
    cv2.circle(image, (500, 300), 40, (0, 0, 255), 3)
    cv2.putText(image, "SEAL", (480, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return image

def run_integration_test():
    """Run integration test with sample image"""
    print("Running integration test...")
    
    try:
        # Create test image
        test_image = create_test_image()
        
        # Save temporary image
        temp_dir = tempfile.mkdtemp()
        test_image_path = os.path.join(temp_dir, 'test_document.jpg')
        cv2.imwrite(test_image_path, test_image)
        
        print(f"Created test image: {test_image_path}")
        
        # Test barcode scanner
        print("Testing barcode scanner...")
        scanner = BarcodeScanner()
        barcode_result = scanner.scan_document(test_image_path)
        
        if barcode_result.get('success'):
            print(f"Found {barcode_result['total_count']} barcodes")
            report = scanner.generate_report(barcode_result)
            print(f"Barcode risk assessment: {report['risk_assessment']['overall_risk']:.3f}")
        else:
            print(f"Barcode scanning failed: {barcode_result.get('error')}")
        
        # Test stamp detector
        print("Testing stamp detector...")
        detector = StampDetector()
        stamp_result = detector.detect_stamps(test_image_path)
        
        if stamp_result.get('success'):
            print(f"Found {stamp_result['total_count']} stamps")
            print(f"Overall assessment: {stamp_result['assessment']['recommendation']}")
        else:
            print(f"Stamp detection failed: {stamp_result.get('error')}")
        
        # Test document analyzer
        print("Testing document analyzer...")
        analyzer = DocumentAnalyzer()
        analysis_result = analyzer.predict_document_authenticity(test_image_path)
        
        if 'error' not in analysis_result:
            print(f"Prediction: {analysis_result.get('prediction')}")
            print(f"Confidence: {analysis_result.get('confidence', 0):.3f}")
            print(f"Method: {analysis_result.get('method')}")
        else:
            print(f"Analysis failed: {analysis_result.get('error')}")
        
        # Clean up
        shutil.rmtree(temp_dir)
        print("Integration test completed successfully")
        
    except Exception as e:
        print(f"Integration test failed: {str(e)}")

def main():
    """Main test function"""
    print("Fake Legal Document Detection System - Test Suite")
    print("=" * 60)
    
    # Run unit tests
    print("\nRunning unit tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run integration test
    print("\n" + "=" * 60)
    run_integration_test()
    
    print("\n" + "=" * 60)
    print("All tests completed!")

if __name__ == "__main__":
    main()
