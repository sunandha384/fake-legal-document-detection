# Installation Guide

## System Requirements

- Python 3.8 or higher
- MongoDB (optional, for database features)
- 8GB RAM minimum (16GB recommended)
- 2GB free disk space

## Quick Start

### 1. Clone the Repository
```bash
git clone <repository-url>
cd fake-legal-document-detection
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Environment
```bash
python run.py setup
```

### 5. Run the Application
```bash
# Web interface
python run.py web

# Command line analysis
python run.py analyze --file path/to/document.pdf

# Train models
python run.py train

# Run tests
python run.py test
```

## Detailed Installation

### Prerequisites

#### Python Installation
- Download Python 3.8+ from [python.org](https://python.org)
- Ensure pip is installed and updated
- Add Python to system PATH

#### MongoDB Installation (Optional)
- Download MongoDB from [mongodb.com](https://mongodb.com)
- Install and start MongoDB service
- Default connection: `mongodb://localhost:27017/`

#### System Dependencies

**Windows:**
```bash
# Install Microsoft Visual C++ Build Tools
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# Install Tesseract OCR
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
```

**Linux:**
```bash
sudo apt update
sudo apt install python3-dev python3-pip
sudo apt install libgl1-mesa-glx libglib2.0-0
sudo apt install tesseract-ocr tesseract-ocr-eng
sudo apt install libsm6 libxext6 libxrender-dev
```

**Mac:**
```bash
brew install python tesseract
```

### Package Installation

#### Core Dependencies
```bash
pip install opencv-python==4.8.1.78
pip install pyzbar==0.1.9
pip install Pillow==10.0.1
pip install numpy==1.24.3
pip install scikit-learn==1.3.0
pip install tensorflow==2.13.0
pip install matplotlib==3.7.2
pip install flask==2.3.3
pip install flask-cors==4.0.0
pip install pymongo==4.5.0
pip install python-magic==0.4.27
pip install pdf2image==1.16.3
pip install easyocr==1.7.0
pip install torch==2.0.1
pip install torchvision==0.15.2
pip install ultralytics==8.0.196
pip install reportlab==4.0.4
pip install pandas==2.0.3
pip install seaborn==0.12.2
pip install plotly==5.15.0
pip install werkzeug==2.3.7
```

#### GPU Support (Optional)
```bash
# For NVIDIA GPUs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For AMD GPUs (ROCm)
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2
```

### Configuration

#### Environment Variables
Create `.env` file:
```bash
MONGODB_CONNECTION_STRING=mongodb://localhost:27017/
DATABASE_NAME=legal_docs_db
UPLOAD_FOLDER=web_app/static/uploads
MAX_FILE_SIZE=10485760
SECRET_KEY=your-secret-key-here
```

#### Configuration File
Edit `config.json` to customize settings:
```json
{
  "upload_folder": "web_app/static/uploads",
  "max_file_size": 10485760,
  "allowed_extensions": [".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"],
  "confidence_threshold": 0.6,
  "risk_threshold": 0.7
}
```

### Database Setup

#### MongoDB Setup
```bash
# Start MongoDB service
sudo systemctl start mongod  # Linux
brew services start mongodb-community  # Mac
net start MongoDB  # Windows

# Create database and indexes
python -c "
from src.database_manager import get_db_manager
db = get_db_manager()
if db.is_connected():
    db.create_indexes()
    print('Database setup complete')
else:
    print('Database connection failed')
"
```

#### Alternative: File-based Storage
If you don't want to use MongoDB, the system will work with file-based storage automatically.

### Model Setup

#### Pre-trained Models
The system includes basic models. For better accuracy:

1. **Download Pre-trained Models:**
```bash
# Download YOLOv8 for stamp detection
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.save('models/stamp_detection_model.pt')
"
```

2. **Train Custom Models:**
```bash
# Place training data in data/train/
python run.py train
```

### Testing Installation

#### Run Test Suite
```bash
python run.py test
```

#### Test Web Interface
```bash
python run.py web
# Open http://localhost:5000 in browser
```

#### Test CLI Analysis
```bash
# Create a test document or use an existing one
python run.py analyze --file path/to/test/document.pdf
```

## Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# Error: ModuleNotFoundError
Solution: Check virtual environment activation and Python PATH
```

#### 2. Tesseract OCR Issues
```bash
# Error: TesseractNotFoundError
Solution: Install Tesseract OCR and add to PATH
# Windows: Add C:\Program Files\Tesseract-OCR to PATH
# Linux: sudo apt install tesseract-ocr
```

#### 3. MongoDB Connection Issues
```bash
# Error: Connection refused
Solution: Start MongoDB service or use file-based storage
```

#### 4. GPU Issues
```bash
# Error: CUDA out of memory
Solution: Use CPU version or reduce batch size
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

#### 5. Permission Issues
```bash
# Error: Permission denied
Solution: Run with appropriate permissions or change directory
chmod +x run.py  # Linux/Mac
```

### Performance Optimization

#### 1. GPU Acceleration
```bash
# Enable GPU for faster processing
export CUDA_VISIBLE_DEVICES=0
```

#### 2. Memory Optimization
```bash
# Reduce memory usage
export OMP_NUM_THREADS=1
```

#### 3. Parallel Processing
```bash
# Enable multiprocessing
export PYTHONUNBUFFERED=1
```

### Docker Installation (Alternative)

#### Dockerfile
```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    tesseract-ocr \
    tesseract-ocr-eng

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "run.py", "web"]
```

#### Docker Commands
```bash
# Build image
docker build -t legal-detector .

# Run container
docker run -p 5000:5000 legal-detector

# With volume mount
docker run -p 5000:5000 -v $(pwd)/data:/app/data legal-detector
```

## Verification

### System Check
Run this script to verify installation:
```python
# check_installation.py
import sys
import cv2
import torch
from pymongo import MongoClient

print("Python version:", sys.version)
print("OpenCV version:", cv2.__version__)
print("PyTorch version:", torch.__version__)

# Check GPU
if torch.cuda.is_available():
    print("GPU available:", torch.cuda.get_device_name(0))
else:
    print("GPU not available (using CPU)")

# Check MongoDB
try:
    client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=1000)
    client.admin.command('ismaster')
    print("MongoDB connected")
except:
    print("MongoDB not available")
```

### Performance Benchmark
```bash
python -c "
import time
from src.document_analyzer import DocumentAnalyzer

analyzer = DocumentAnalyzer()
start_time = time.time()
# Test with sample image
result = analyzer.predict_document_authenticity('data/samples/test.jpg')
end_time = time.time()
print(f'Analysis time: {end_time - start_time:.2f} seconds')
"
```

## Next Steps

1. **Upload Sample Documents**: Place sample documents in `data/samples/`
2. **Configure Settings**: Modify `config.json` for your specific needs
3. **Train Models**: Use your own data to improve accuracy
4. **Deploy**: Set up production environment with proper security

## Support

For issues and questions:
- Check the troubleshooting section
- Review the test suite for expected behavior
- Create an issue in the repository
- Check documentation in `docs/` folder

## Updates

To update the system:
```bash
git pull origin main
pip install -r requirements.txt --upgrade
python run.py test
```
