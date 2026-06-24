#!/usr/bin/env python3
"""
Main entry point for the Fake Legal Document Detection System
"""

import os
import sys
import argparse
from pathlib import Path

# Add src directory to path
current_dir = Path(__file__).parent
src_dir = current_dir / 'src'
sys.path.append(str(src_dir))

def setup_environment():
    """Setup the environment and check dependencies"""
    print("Setting up environment...")
    
    # Check if required directories exist
    required_dirs = [
        'src',
        'models', 
        'web_app',
        'web_app/templates',
        'web_app/static',
        'web_app/static/uploads',
        'data',
        'data/train',
        'data/test',
        'data/samples'
    ]
    
    for dir_path in required_dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("Environment setup complete!")

def run_web_app():
    """Run the web application"""
    print("Starting web application...")
    
    # Change to web_app directory
    web_app_path = os.path.join(os.path.dirname(__file__), 'web_app')
    os.chdir(web_app_path)
    
    # Add current directory to path for imports
    sys.path.insert(0, web_app_path)
    sys.path.insert(0, os.path.dirname(__file__))
    
    # Import and run Flask app
    from app import app
    app.run(host='0.0.0.0', port=5000, debug=True)

def run_cli_analysis(file_path):
    """Run command line analysis"""
    print(f"Analyzing document: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found")
        return
    
    # Import analyzer
    from document_analyzer import DocumentAnalyzer
    from barcode_scanner import BarcodeScanner
    from stamp_detector import StampDetector
    from utils import ReportGenerator
    import json
    
    # Initialize components
    analyzer = DocumentAnalyzer()
    scanner = BarcodeScanner()
    detector = StampDetector()
    
    print("Extracting features...")
    
    # Analyze document
    result = analyzer.predict_document_authenticity(file_path)
    
    if 'error' in result:
        print(f"Analysis failed: {result['error']}")
        return
    
    print(f"Prediction: {result.get('prediction')}")
    print(f"Confidence: {result.get('confidence', 0):.3f}")
    print(f"Method: {result.get('method')}")
    
    # Detailed analysis
    print("\nDetailed Analysis:")
    
    # Barcode analysis
    barcode_result = scanner.scan_document(file_path)
    if barcode_result.get('success'):
        barcode_report = scanner.generate_report(barcode_result)
        print(f"Barcodes found: {barcode_report['scan_summary']['total_barcodes']}")
        print(f"Valid barcodes: {barcode_report['scan_summary']['valid_formats']}")
        print(f"Barcode risk: {barcode_report['risk_assessment']['overall_risk']:.3f}")
    
    # Stamp analysis
    stamp_result = detector.detect_stamps(file_path)
    if stamp_result.get('success'):
        print(f"Stamps found: {stamp_result['total_count']}")
        print(f"Authentic stamps: {stamp_result['assessment']['authentic_count']}")
        print(f"Stamp risk: {stamp_result['assessment']['overall_risk']:.3f}")
    
    # Generate report
    document_info = {
        'document_id': f"cli_{os.path.basename(file_path)}",
        'original_filename': os.path.basename(file_path),
        'file_path': file_path,
        'file_size': os.path.getsize(file_path)
    }
    
    report = ReportGenerator.generate_analysis_report(result, document_info)
    
    # Save report
    report_path = f"analysis_report_{os.path.basename(file_path)}.json"
    ReportGenerator.save_report_to_json(report, report_path)
    print(f"\nDetailed report saved to: {report_path}")

def train_models():
    """Train ML models"""
    print("Training ML models...")
    
    from document_analyzer import DocumentAnalyzer
    
    analyzer = DocumentAnalyzer()
    success = analyzer.train_model('data/train')
    
    if success:
        print("Model training completed successfully!")
    else:
        print("Model training failed!")

def run_tests():
    """Run test suite"""
    print("Running test suite...")
    
    import subprocess
    result = subprocess.run([sys.executable, 'test_system.py'], capture_output=True, text=True)
    
    print(result.stdout)
    if result.stderr:
        print("Errors:")
        print(result.stderr)
    
    return result.returncode == 0

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Fake Legal Document Detection System')
    parser.add_argument('command', choices=['web', 'analyze', 'train', 'test', 'setup'],
                       help='Command to run')
    parser.add_argument('--file', '-f', help='File path for analysis')
    parser.add_argument('--port', '-p', type=int, default=5000, help='Port for web server')
    
    args = parser.parse_args()
    
    # Setup environment
    setup_environment()
    
    if args.command == 'setup':
        print("Setup complete!")
    
    elif args.command == 'web':
        run_web_app()
    
    elif args.command == 'analyze':
        if not args.file:
            print("Error: Please provide a file path using --file")
            return
        run_cli_analysis(args.file)
    
    elif args.command == 'train':
        train_models()
    
    elif args.command == 'test':
        success = run_tests()
        if success:
            print("All tests passed!")
        else:
            print("Some tests failed!")
            sys.exit(1)

if __name__ == "__main__":
    main()
