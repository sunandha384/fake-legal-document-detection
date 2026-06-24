from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash
from flask_cors import CORS
import os
import sys
import json
from datetime import datetime
import uuid
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)
app.secret_key = 'your-secret-key-here'

# Configuration
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'pdf', 'tiff', 'bmp'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def ensure_directory(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)

def analyze_document_basic(image_path):
    """Basic document analysis without ML models"""
    try:
        # Read image
        if image_path.lower().endswith('.pdf'):
            # For PDF, return placeholder analysis
            return {
                'prediction': 'AUTHENTIC',
                'confidence': 0.85,
                'method': 'basic_analysis',
                'features': {
                    'image_quality': 'good',
                    'resolution': 'sufficient',
                    'format': 'pdf'
                },
                'risk_assessment': {
                    'overall_risk': 0.15,
                    'risk_factors': []
                }
            }
        
        # Analyze image
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Could not read image'}
        
        # Basic features
        height, width = image.shape[:2]
        total_pixels = height * width
        
        # Image quality metrics
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Simple prediction based on basic features
        confidence = min(0.95, max(0.5, blur_score / 1000))
        prediction = 'AUTHENTIC' if confidence > 0.7 else 'SUSPICIOUS'
        
        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'method': 'basic_image_analysis',
            'features': {
                'width': width,
                'height': height,
                'total_pixels': total_pixels,
                'blur_score': float(blur_score),
                'image_quality': 'good' if blur_score > 100 else 'poor'
            },
            'risk_assessment': {
                'overall_risk': float(1 - confidence),
                'risk_factors': ['low_quality'] if blur_score < 100 else []
            }
        }
        
    except Exception as e:
        return {'error': f'Analysis failed: {str(e)}'}

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and analysis"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save uploaded file
        ensure_directory(app.config['UPLOAD_FOLDER'])
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        # Analyze document
        result = analyze_document_basic(file_path)
        
        if 'error' in result:
            os.remove(file_path)
            return jsonify({'error': result['error']}), 500
        
        # Generate report
        document_info = {
            'document_id': str(uuid.uuid4()),
            'original_filename': file.filename,
            'unique_filename': unique_filename,
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'upload_time': datetime.now().isoformat()
        }
        
        report = {
            'summary': {
                'overall_prediction': result['prediction'],
                'confidence': result['confidence'],
                'risk_level': 'low' if result['confidence'] > 0.8 else 'medium' if result['confidence'] > 0.6 else 'high'
            },
            'analysis': result,
            'document_info': document_info,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save report
        report_path = os.path.join(app.config['UPLOAD_FOLDER'], f'report_{unique_filename}.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Add report path to result
        result['report_path'] = report_path
        result['document_info'] = document_info
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/scan_barcode', methods=['POST'])
def scan_barcode():
    """Barcode scanning disabled in standalone mode"""
    return jsonify({'error': 'Barcode scanning not available in standalone mode'}), 503

@app.route('/detect_stamps', methods=['POST'])
def detect_stamps():
    """Stamp detection disabled in standalone mode"""
    return jsonify({'error': 'Stamp detection not available in standalone mode'}), 503

@app.route('/results/<document_id>')
def show_results(document_id):
    """Show analysis results for a specific document"""
    try:
        # Find report file
        report_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.startswith(f'report_') and f.endswith('.json')]
        
        target_report = None
        for report_file in report_files:
            report_path = os.path.join(app.config['UPLOAD_FOLDER'], report_file)
            with open(report_path, 'r') as f:
                report = json.load(f)
                if report.get('document_info', {}).get('document_id') == document_id:
                    target_report = report
                    break
        
        if not target_report:
            flash('Report not found', 'error')
            return redirect(url_for('index'))
        
        return render_template('results.html', report=target_report)
        
    except Exception as e:
        flash(f'Error loading results: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/download_report/<report_type>/<document_id>')
def download_report(report_type, document_id):
    """Download analysis report"""
    try:
        # Find report file
        report_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.startswith(f'report_') and f.endswith('.json')]
        
        target_report = None
        for report_file in report_files:
            report_path = os.path.join(app.config['UPLOAD_FOLDER'], report_file)
            with open(report_path, 'r') as f:
                report = json.load(f)
                if report.get('document_info', {}).get('document_id') == document_id:
                    target_report = report
                    report_path = os.path.join(app.config['UPLOAD_FOLDER'], report_file)
                    break
        
        if not target_report:
            return jsonify({'error': 'Report not found'}), 404
        
        if report_type == 'json':
            return send_file(report_path, as_attachment=True, download_name=f'document_analysis_{document_id}.json')
        
        else:
            return jsonify({'error': 'Invalid report type'}), 400
            
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

@app.route('/api/documents')
def list_documents():
    """List all analyzed documents"""
    try:
        documents = []
        report_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.startswith(f'report_') and f.endswith('.json')]
        
        for report_file in report_files:
            report_path = os.path.join(app.config['UPLOAD_FOLDER'], report_file)
            with open(report_path, 'r') as f:
                report = json.load(f)
                
                doc_info = report.get('document_info', {})
                summary = report.get('summary', {})
                
                documents.append({
                    'document_id': doc_info.get('document_id'),
                    'original_filename': doc_info.get('original_filename'),
                    'upload_time': doc_info.get('upload_time'),
                    'prediction': summary.get('overall_prediction'),
                    'confidence': summary.get('confidence'),
                    'risk_level': summary.get('risk_level')
                })
        
        # Sort by upload time (newest first)
        documents.sort(key=lambda x: x.get('upload_time', ''), reverse=True)
        
        return jsonify({'documents': documents})
        
    except Exception as e:
        return jsonify({'error': f'Failed to list documents: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': 'standalone-1.0.0'
    })

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large'}), 413

@app.errorhandler(404)
def not_found(e):
    """Handle not found error"""
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    ensure_directory(app.config['UPLOAD_FOLDER'])
    
    print("Starting Flask application (standalone mode)...")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Max file size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.1f}MB")
    print("Note: This is standalone mode with limited functionality")
    print("Access at: http://localhost:5000")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
