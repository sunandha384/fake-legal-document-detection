from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash
from flask_cors import CORS
import os
import sys
import json
from datetime import datetime
import uuid
from werkzeug.utils import secure_filename

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from document_analyzer import DocumentAnalyzer
from barcode_scanner import BarcodeScanner
from stamp_detector import StampDetector
from utils import FileUtils, ValidationUtils, ReportGenerator, ConfigManager

app = Flask(__name__)
CORS(app)
app.secret_key = 'your-secret-key-here'

# Load configuration
config = ConfigManager.load_config()
app.config['UPLOAD_FOLDER'] = config['upload_folder']
app.config['MAX_CONTENT_LENGTH'] = config['max_file_size']
app.config['ALLOWED_EXTENSIONS'] = set(config['allowed_extensions'])

# Ensure upload directory exists
FileUtils.ensure_directory(app.config['UPLOAD_FOLDER'])

# Initialize analyzer
analyzer = DocumentAnalyzer()

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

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
        
        # Validate file
        is_valid, message = ValidationUtils.validate_file_upload(file)
        if not is_valid:
            return jsonify({'error': message}), 400
        
        # Save uploaded file
        file_path, unique_filename = FileUtils.save_uploaded_file(file, app.config['UPLOAD_FOLDER'])
        
        # Process file
        if file.filename.lower().endswith('.pdf'):
            # Convert PDF to images
            pdf_images_folder = os.path.join(app.config['UPLOAD_FOLDER'], f'pdf_{unique_filename}')
            image_paths = FileUtils.convert_pdf_to_images(file_path, pdf_images_folder)
            
            if not image_paths:
                os.remove(file_path)
                return jsonify({'error': 'Failed to convert PDF to images'}), 400
            
            # Analyze first page
            analysis_image = image_paths[0]
        else:
            # Process image directly
            analysis_image = file_path
            image_paths = [file_path]
        
        # Analyze document
        result = analyzer.predict_document_authenticity(analysis_image)
        
        if 'error' in result:
            # Clean up files
            for path in image_paths:
                if os.path.exists(path):
                    os.remove(path)
            return jsonify({'error': result['error']}), 500
        
        # Generate report
        document_info = {
            'document_id': str(uuid.uuid4()),
            'original_filename': file.filename,
            'unique_filename': unique_filename,
            'file_path': file_path,
            'analysis_image': analysis_image,
            'all_pages': image_paths,
            'file_size': os.path.getsize(file_path),
            'upload_time': datetime.now().isoformat()
        }
        
        report = ReportGenerator.generate_analysis_report(result, document_info)
        
        # Save report
        report_path = os.path.join(app.config['UPLOAD_FOLDER'], f'report_{unique_filename}.json')
        ReportGenerator.save_report_to_json(report, report_path)
        
        # Add report path to result
        result['report_path'] = report_path
        result['document_info'] = document_info
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/scan_barcode', methods=['POST'])
def scan_barcode():
    """Scan barcodes in uploaded document"""
    try:
        data = request.get_json()
        image_path = data.get('image_path')
        
        if not image_path or not os.path.exists(image_path):
            return jsonify({'error': 'Invalid image path'}), 400
        
        scanner = BarcodeScanner()
        result = scanner.scan_document(image_path)
        
        if result.get('success'):
            report = scanner.generate_report(result)
            return jsonify(report)
        else:
            return jsonify({'error': result.get('error', 'Barcode scanning failed')}), 500
            
    except Exception as e:
        return jsonify({'error': f'Barcode scanning failed: {str(e)}'}), 500

@app.route('/detect_stamps', methods=['POST'])
def detect_stamps():
    """Detect stamps in uploaded document"""
    try:
        data = request.get_json()
        image_path = data.get('image_path')
        
        if not image_path or not os.path.exists(image_path):
            return jsonify({'error': 'Invalid image path'}), 400
        
        detector = StampDetector()
        result = detector.detect_stamps(image_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Stamp detection failed: {str(e)}'}), 500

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
        
        elif report_type == 'html':
            # Generate HTML report
            html_report_path = os.path.join(app.config['UPLOAD_FOLDER'], f'report_{document_id}.html')
            ReportGenerator.save_report_to_html(target_report, html_report_path)
            return send_file(html_report_path, as_attachment=True, download_name=f'document_analysis_{document_id}.html')
        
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

@app.route('/api/train_model', methods=['POST'])
def train_model():
    """Train the ML model (for development/testing)"""
    try:
        # This would typically use a training dataset
        # For now, we'll use the built-in training method
        success = analyzer.train_model('data/train')
        
        if success:
            return jsonify({'message': 'Model trained successfully'})
        else:
            return jsonify({'error': 'Model training failed'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Training failed: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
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
    FileUtils.ensure_directory(app.config['UPLOAD_FOLDER'])
    
    # Train model if not exists (for demo purposes)
    if analyzer.document_classifier is None:
        print("Training initial model...")
        analyzer.train_model('data/train')
    
    print("Starting Flask application...")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Max file size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.1f}MB")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
