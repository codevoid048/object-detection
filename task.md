Create a complete Django web application for object detection with the following requirements:

PROJECT OVERVIEW:
- Real-time object detection system for adverse weather conditions
- Upload images/videos, process with local YOLO ONNX model (no HuggingFace dependency), display results
- No authentication or database needed
- Deploy to Render

TECH STACK:
- Django 5.0
- Django REST Framework (optional, for API endpoints)
- Bootstrap 5 for styling
- OpenCV for video processing
- Pillow for image processing and annotations
- onnxruntime for model inference (CPU only)
- numpy for tensor manipulation

PROJECT STRUCTURE:
django-backend/
├── manage.py
├── config/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── detection/
│   ├── views.py
│   ├── urls.py
│   ├── forms.py
│   ├── services/
│   │   └── onnx_predictor.py
│   ├── utils/
│   │   ├── image_processor.py
│   │   ├── video_processor.py
│   │   └── file_cleanup.py
│   └── templates/detection/
│       ├── base.html
│       ├── index.html
│       ├── upload.html
│       └── results.html
├── models/
│   └── model.onnx
├── static/
│   ├── css/style.css
│   └── js/main.js
├── media/temp/
├── media/processed/
├── requirements.txt
├── .env
├── .env.example
├── Procfile
├── runtime.txt
└── README.md

PAGES NEEDED:

1. LANDING PAGE (index.html):
   - Hero section with project title: "Real-Time Object Detection in Adverse Weather Conditions"
   - Problem statement section
   - Objectives section
   - Technology stack overview
  - "Launch Demo" button linking to upload page
   - Team details in footer
   - Professional, clean Bootstrap design

2. UPLOAD PAGE (upload.html):
   - File upload form with drag-and-drop support
   - Accept: .jpg, .jpeg, .png, .mp4
   - Max file size: 50MB for videos, 10MB for images
   - Radio buttons to select: Image or Video
   - Loading spinner when processing
   - Upload button that submits to detection view

3. RESULTS PAGE (results.html):
   - Side-by-side comparison layout:
     * Left: Original image/video
     * Right: Processed image/video with bounding boxes
   - Display metadata:
     * Number of detections
     * Processing time
     * Detected classes and confidence scores
     * File size and dimensions
   - "Upload Another" button
   - Download processed image/video button
   - Copy shareable link button

BACKEND LOGIC:

detection/views.py:
- index(): Render landing page
- upload(): Render upload page
- detect(): Handle file upload, process, redirect to results
- results(): Display detection results

detection/services/onnx_predictor.py:
- Class: YOLOv11ONNXPredictor
  * __init__(onnx_model_path)
  * preprocess(image_bgr)
  * postprocess(output, original_img_shape)
  * predict(image_bgr)
  * Use only providers=['CPUExecutionProvider']
  * Load model once and reuse singleton instance

Model assumptions and constants:
- Model path: models/model.onnx
- Input size: 640x640
- Class labels: ['Bus', 'Car', 'Motorcycle', 'Pickup', 'Truck']
- Confidence threshold default: 0.25
- Output format expected from YOLO ONNX export:
  * Typical shape: (1, N, 5 + num_classes)
  * For 5 classes: (1, N, 10)
  * If output differs, auto-adapt parsing and log the output shape

detection/utils/image_processor.py:
- Function: process_image(image_path, predictor) -> tuple[processed_image_path, metadata]
  * Open with OpenCV for inference
  * Run ONNX predictor
  * Draw bounding boxes and labels with Pillow
  * Save processed image
  * Return output path + metadata

detection/utils/video_processor.py:
- Function: process_video(video_path, predictor) -> tuple[processed_video_path, metadata]
  * Extract frames using OpenCV
  * Process each frame through predictor
  * Draw annotations frame-by-frame
  * Stitch frames back to mp4
  * Return output path + metadata

detection/forms.py:
- FileUploadForm with fields:
  * file = FileField(required=True)
  * file_type = ChoiceField(choices: 'image', 'video')
  * Validation for file size and file extension

CONFIGURATION:

settings.py additions:
- MEDIA_URL = '/media/'
- MEDIA_ROOT = BASE_DIR / 'media'
- FILE_UPLOAD_MAX_MEMORY_SIZE = 52428800  # 50MB
- ALLOWED_HOSTS = ['*']
- STATIC_URL = '/static/'
- STATICFILES_DIRS = [BASE_DIR / 'static']
- STATIC_ROOT = BASE_DIR / 'staticfiles'
- Whitenoise middleware enabled

.env file:
DEBUG=True
SECRET_KEY=your-secret-key
MODEL_PATH=models/model.onnx
CONF_THRESHOLD=0.25
NMS_THRESHOLD=0.45
MAX_IMAGE_MB=10
MAX_VIDEO_MB=50

requirements.txt:
Django==5.0.0
django-cors-headers==4.3.1
Pillow==10.1.0
opencv-python==4.9.0.80
onnxruntime==1.17.1
numpy==1.26.4
python-decouple==3.8
gunicorn==21.2.0
whitenoise==6.6.0

URLS STRUCTURE:
- / -> Landing page
- /upload/ -> Upload page
- /detect/ -> Process file (POST)
- /results/<uuid>/ -> Results page
- /media/ -> Serve uploaded and processed files

STYLING REQUIREMENTS:
- Use Bootstrap 5
- Responsive design (mobile-friendly)
- Loading spinner during processing
- Clean, professional look
- Color scheme: Blue primary, white/gray secondary
- Smooth transitions and hover effects

ONNX INFERENCE REQUIREMENTS:
- CPU-only runtime (do not use CUDA provider)
- Preprocess:
  * Resize to 640x640
  * BGR -> RGB
  * Normalize to [0, 1]
  * Transpose HWC -> CHW
  * Add batch dimension
- Postprocess:
  * Parse YOLO output tensor
  * Convert xywh to xyxy
  * Rescale boxes to original image size
  * Apply confidence threshold
  * Apply NMS to reduce duplicates

DRAWING BOUNDING BOXES:
- Use Pillow ImageDraw
- Rectangle color: Red (#FF0000)
- Line width: 3 pixels
- Label format: "{class_name} {confidence:.2f}"
- Label background: Semi-transparent black
- Label text color: White

ERROR HANDLING:
- Invalid file type -> Show error message, redirect to upload
- File too large -> Show error message with size limit
- ONNX model missing/unreadable -> Show "Model unavailable, contact admin"
- Inference error -> Show "Processing failed, try again"
- Timeout/long processing -> Show "Processing taking too long, try smaller file"

DEPLOYMENT READY:
- Use Whitenoise for static files
- Use gunicorn for production server
- Environment variables via python-decouple
- Procfile for Render: web: gunicorn config.wsgi
- Include runtime.txt with Python version
- Ensure models/model.onnx is included in deployment artifact

ADDITIONAL FEATURES:
- Temporary file cleanup (delete files older than 1 hour)
- Progress bar for video processing (optional)
- Download button for processed files
- Copy shareable link button
- Metadata display: processing time, file size, dimensions

CODE QUALITY:
- Type hints where applicable
- Docstrings for functions
- Error handling with try-except
- Logging for debugging
- Clean, readable code
- Comments for complex logic only

GENERATE:
1. Complete file structure with all files
2. Full code for each Python file
3. Complete HTML templates with styling
4. CSS and JavaScript files
5. Configuration files (settings.py, urls.py)
6. requirements.txt
7. README.md with setup instructions
8. .env.example template

INSTRUCTIONS:
- Use UV as package manager, not pip
- Always run: source .venv/bin/activate before project commands
- Install dependency with UV equivalent: uv add onnxruntime
- Runtime must be CPU only

Make it production-ready, well-structured, and easy to deploy to Render.