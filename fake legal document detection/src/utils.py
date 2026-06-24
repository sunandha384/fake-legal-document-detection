import os
import cv2
import numpy as np
from PIL import Image
import pdf2image
import json
from datetime import datetime
import hashlib
import uuid
import shutil

class FileUtils:
    @staticmethod
    def ensure_directory(directory_path):
        """Ensure directory exists"""
        os.makedirs(directory_path, exist_ok=True)
    
    @staticmethod
    def get_file_hash(file_path):
        """Calculate MD5 hash of file"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    @staticmethod
    def save_uploaded_file(file, upload_folder):
        """Save uploaded file with unique name"""
        FileUtils.ensure_directory(upload_folder)
        
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        file_path = os.path.join(upload_folder, unique_filename)
        
        # Save file
        file.save(file_path)
        
        return file_path, unique_filename
    
    @staticmethod
    def convert_pdf_to_images(pdf_path, output_folder):
        """Convert PDF to images"""
        FileUtils.ensure_directory(output_folder)
        
        try:
            images = pdf2image.convert_from_path(pdf_path)
            image_paths = []
            
            for i, image in enumerate(images):
                image_path = os.path.join(output_folder, f"page_{i+1}.jpg")
                image.save(image_path, 'JPEG')
                image_paths.append(image_path)
            
            return image_paths
        except Exception as e:
            print(f"PDF conversion error: {str(e)}")
            return []
    
    @staticmethod
    def preprocess_image(image_path, target_size=(800, 600)):
        """Preprocess image for analysis"""
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Resize
            image = cv2.resize(image, target_size)
            
            # Enhance
            image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            
            return image
        except Exception as e:
            print(f"Image preprocessing error: {str(e)}")
            return None

class ImageUtils:
    @staticmethod
    def enhance_contrast(image):
        """Enhance image contrast"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    @staticmethod
    def remove_shadows(image):
        """Remove shadows from image"""
        rgb_planes = cv2.split(image)
        result_planes = []
        
        for plane in rgb_planes:
            dilated_img = cv2.dilate(plane, np.ones((7,7), np.uint8))
            bg_img = cv2.medianBlur(dilated_img, 21)
            diff_img = 255 - cv2.absdiff(plane, bg_img)
            norm_img = cv2.normalize(diff_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UCV)
            result_planes.append(norm_img)
        
        return cv2.merge(result_planes)
    
    @staticmethod
    def deskew_image(image):
        """Deskew image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
        
        if lines is not None:
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                angles.append(angle)
            
            if angles:
                median_angle = np.median(angles)
                
                if abs(median_angle) > 45:
                    median_angle = median_angle - 90 if median_angle > 0 else median_angle + 90
                
                h, w = image.shape[:2]
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                rotated = cv2.warpAffine(image, rotation_matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                return rotated
        
        return image

class ValidationUtils:
    @staticmethod
    def validate_file_upload(file):
        """Validate uploaded file"""
        if not file or file.filename == '':
            return False, "No file selected"
        
        # Check file extension
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.tiff', '.bmp'}
        file_extension = os.path.splitext(file.filename)[1].lower()
        
        if file_extension not in allowed_extensions:
            return False, f"File type {file_extension} not allowed"
        
        # Check file size (max 10MB)
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > 10 * 1024 * 1024:  # 10MB
            return False, "File size too large (max 10MB)"
        
        return True, "File valid"
    
    @staticmethod
    def validate_image_quality(image):
        """Validate image quality for analysis"""
        if image is None:
            return False, "Invalid image"
        
        height, width = image.shape[:2]
        
        # Check minimum resolution
        if height < 300 or width < 300:
            return False, "Image resolution too low"
        
        # Check if image is too dark or too bright
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        
        if brightness < 50:
            return False, "Image too dark"
        elif brightness > 200:
            return False, "Image too bright"
        
        # Check contrast
        contrast = np.std(gray)
        if contrast < 20:
            return False, "Low contrast"
        
        return True, "Image quality acceptable"

class ReportGenerator:
    @staticmethod
    def generate_analysis_report(analysis_results, document_info):
        """Generate comprehensive analysis report"""
        report = {
            'document_info': document_info,
            'analysis_timestamp': datetime.now().isoformat(),
            'summary': {
                'overall_prediction': analysis_results.get('prediction', 'unknown'),
                'confidence': analysis_results.get('confidence', 0.0),
                'risk_level': ReportGenerator._calculate_risk_level(analysis_results)
            },
            'barcode_analysis': analysis_results.get('features', {}).get('barcode_features', {}),
            'stamp_analysis': analysis_results.get('features', {}).get('stamp_features', {}),
            'text_analysis': analysis_results.get('features', {}).get('text_features', {}),
            'layout_analysis': analysis_results.get('features', {}).get('layout_features', {}),
            'image_quality': analysis_results.get('features', {}).get('image_features', {}),
            'recommendations': ReportGenerator._generate_recommendations(analysis_results),
            'detailed_results': analysis_results
        }
        
        return report
    
    @staticmethod
    def _calculate_risk_level(analysis_results):
        """Calculate overall risk level"""
        prediction = analysis_results.get('prediction', 'unknown')
        confidence = analysis_results.get('confidence', 0.0)
        
        if prediction == 'authentic' and confidence > 0.8:
            return 'low'
        elif prediction == 'authentic' and confidence > 0.6:
            return 'medium'
        elif prediction == 'suspicious':
            return 'high'
        elif prediction == 'fake':
            return 'critical'
        else:
            return 'unknown'
    
    @staticmethod
    def _generate_recommendations(analysis_results):
        """Generate recommendations based on analysis"""
        recommendations = []
        
        prediction = analysis_results.get('prediction', 'unknown')
        confidence = analysis_results.get('confidence', 0.0)
        
        if prediction == 'authentic' and confidence > 0.8:
            recommendations.append("Document appears authentic. No further action needed.")
        elif prediction == 'authentic' and confidence < 0.8:
            recommendations.append("Document likely authentic but manual verification recommended.")
        elif prediction == 'suspicious':
            recommendations.append("Document shows suspicious characteristics. Manual verification required.")
        elif prediction == 'fake':
            recommendations.append("Document appears to be fake. Immediate verification required.")
        
        # Specific recommendations based on features
        features = analysis_results.get('features', {})
        
        barcode_features = features.get('barcode_features', {})
        if barcode_features.get('barcode_count', 0) == 0:
            recommendations.append("No barcodes detected. Consider this unusual for legal documents.")
        
        stamp_features = features.get('stamp_features', {})
        if stamp_features.get('authentic_count', 0) < stamp_features.get('stamp_count', 0):
            recommendations.append("Some stamps appear suspicious. Verify stamp authenticity.")
        
        text_features = features.get('text_features', {})
        if text_features.get('has_legal_terms', 0) < 3:
            recommendations.append("Limited legal terminology detected. Verify document type.")
        
        image_features = features.get('image_features', {})
        if image_features.get('sharpness', 100) < 50:
            recommendations.append("Low image quality may affect analysis accuracy.")
        
        return recommendations
    
    @staticmethod
    def save_report_to_json(report, output_path):
        """Save report to JSON file"""
        try:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            return True
        except Exception as e:
            print(f"Error saving report: {str(e)}")
            return False
    
    @staticmethod
    def save_report_to_html(report, output_path):
        """Save report to HTML file"""
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Document Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .risk-low {{ color: green; }}
                .risk-medium {{ color: orange; }}
                .risk-high {{ color: red; }}
                .risk-critical {{ color: darkred; font-weight: bold; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Document Analysis Report</h1>
                <p><strong>Analysis Date:</strong> {analysis_timestamp}</p>
                <p><strong>Document ID:</strong> {document_id}</p>
            </div>
            
            <div class="section">
                <h2>Summary</h2>
                <p><strong>Prediction:</strong> {prediction}</p>
                <p><strong>Confidence:</strong> {confidence:.2%}</p>
                <p><strong>Risk Level:</strong> <span class="risk-{risk_level}">{risk_level.upper()}</span></p>
            </div>
            
            <div class="section">
                <h2>Barcode Analysis</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>Barcodes Found</td><td>{barcode_count}</td></tr>
                    <tr><td>Valid Barcodes</td><td>{valid_barcode_count}</td></tr>
                    <tr><td>Average Risk Score</td><td>{avg_risk_score:.3f}</td></tr>
                </table>
            </div>
            
            <div class="section">
                <h2>Stamp Analysis</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>Stamps Found</td><td>{stamp_count}</td></tr>
                    <tr><td>Authentic Stamps</td><td>{authentic_count}</td></tr>
                    <tr><td>Average Confidence</td><td>{avg_confidence:.3f}</td></tr>
                </table>
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
                <ul>
                    {recommendations}
                </ul>
            </div>
        </body>
        </html>
        """
        
        try:
            # Extract data for template
            summary = report.get('summary', {})
            barcode_analysis = report.get('barcode_analysis', {})
            stamp_analysis = report.get('stamp_analysis', {})
            recommendations = report.get('recommendations', [])
            
            # Format recommendations
            rec_html = '\n'.join([f'<li>{rec}</li>' for rec in recommendations])
            
            # Fill template
            html_content = html_template.format(
                analysis_timestamp=report.get('analysis_timestamp', 'Unknown'),
                document_id=report.get('document_info', {}).get('document_id', 'Unknown'),
                prediction=summary.get('overall_prediction', 'Unknown'),
                confidence=summary.get('confidence', 0.0),
                risk_level=summary.get('risk_level', 'unknown'),
                barcode_count=barcode_analysis.get('barcode_count', 0),
                valid_barcode_count=barcode_analysis.get('valid_barcode_count', 0),
                avg_risk_score=barcode_analysis.get('avg_risk_score', 0.0),
                stamp_count=stamp_analysis.get('stamp_count', 0),
                authentic_count=stamp_analysis.get('authentic_count', 0),
                avg_confidence=stamp_analysis.get('avg_confidence', 0.0),
                recommendations=rec_html
            )
            
            with open(output_path, 'w') as f:
                f.write(html_content)
            
            return True
        except Exception as e:
            print(f"Error saving HTML report: {str(e)}")
            return False

class ConfigManager:
    @staticmethod
    def load_config(config_path='config.json'):
        """Load configuration from JSON file"""
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    return json.load(f)
            else:
                return ConfigManager.get_default_config()
        except Exception as e:
            print(f"Error loading config: {str(e)}")
            return ConfigManager.get_default_config()
    
    @staticmethod
    def get_default_config():
        """Get default configuration"""
        return {
            'upload_folder': 'web_app/static/uploads',
            'max_file_size': 10 * 1024 * 1024,  # 10MB
            'allowed_extensions': ['.jpg', '.jpeg', '.png', '.pdf', '.tiff', '.bmp'],
            'image_size': (800, 600),
            'confidence_threshold': 0.6,
            'risk_threshold': 0.7,
            'database': {
                'host': 'localhost',
                'port': 27017,
                'name': 'legal_docs_db'
            }
        }
    
    @staticmethod
    def save_config(config, config_path='config.json'):
        """Save configuration to JSON file"""
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving config: {str(e)}")
            return False
