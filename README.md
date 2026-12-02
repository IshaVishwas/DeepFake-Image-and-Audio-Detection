# DeepTrust AI – Multimodal Deepfake Detection System

**DeepTrust AI** is a multimodal deepfake detection system designed to identify manipulated digital content through facial images and audio recordings. It combines computer vision, deep learning, and audio signal processing to analyse media and classify it as Real or Fake.

The system consists of two independent detection modules:

- **Image Deepfake Detection:** Analyses facial images to identify visual manipulation patterns.
- **Audio Deepfake Detection:** Analyses audio recordings to identify characteristics associated with manipulated or synthetic speech.

Both modules are integrated into a Flask-based web application that allows users to upload media and receive detection results.

## Features

- Multimodal deepfake detection using image and audio inputs.
- Separate image and audio processing pipelines.
- Multiple feature extraction techniques for image analysis.
- Deep learning-based classification.
- Audio signal processing using Librosa.
- Flask-based backend integration.
- Web interface for media uploads and prediction results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Audio Processing | Librosa |
| CNN Architecture | ResNet18 |
| Classification | Attention Mechanism, MLP |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |

# 1. Image Deepfake Detection Module

The image detection module identifies manipulated facial images by extracting and analysing different visual characteristics.

### Image Processing Workflow

**Step 1: Image Preprocessing**

- Accepts facial images as input.
- Resizes images to 128 × 128 pixels.
- Prepares the input for feature extraction.

**Step 2: Feature Extraction**

The image pipeline uses four feature extraction branches:

| Technique | Purpose |
|---|---|
| 2D Fast Fourier Transform (FFT) | Analyses frequency-domain patterns and image characteristics. |
| Canny Edge Detection | Extracts facial edges, boundaries, and structural information. |
| ResNet18 | Extracts deep visual features and texture patterns. |
| Laplacian Operator | Captures fine details and rapid changes in image intensity. |

**Step 3: Feature Fusion**

Features from the four branches are concatenated into a combined **448-dimensional feature vector**.

**Step 4: Attention Mechanism**

The combined feature representation passes through an attention mechanism to help emphasise informative features.

**Step 5: Classification**

An MLP (Multi-Layer Perceptron) classifier processes the extracted representation and predicts whether the image is Real or Fake.

### Image Pipeline Architecture

```text
             Input Image
                  |
           Preprocessing
              128×128
                  |
       +----------+----------+
       |          |          |
      2D FFT    Canny     ResNet18
       |          |          |
       +----------+----------+
                  |
              Laplacian
                  |
         Feature Extraction
                  |
         Feature Concatenation
               448-D
                  |
         Attention Mechanism
                  |
            MLP Classifier
                  |
            Real / Fake
```

### Image Dataset

The image model was trained using:

- **140K Real and Fake Faces (Kaggle):** Used for initial training.
- **FaceForensics++:** Extracted video frames were used for further training and fine-tuning.

### Image Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 94.05% |
| ROC-AUC | 97.12% |
| F1-Score | 94.57% |

These results represent the reported evaluation performance of the image detection model.

# 2. Audio Deepfake Detection Module

The audio detection module analyses uploaded audio recordings to identify potential signs of synthetic or manipulated speech.

It uses audio processing techniques and deep learning to extract relevant information from audio signals and perform classification.

### Audio Processing Workflow

**Step 1: Audio Input**

- Accepts an audio recording uploaded by the user.
- Loads the audio for processing.

**Step 2: Audio Preprocessing**

- Processes the audio signal using Librosa.
- Prepares the audio input for feature extraction and model inference.

**Step 3: Audio Feature Analysis**

The audio detection pipeline focuses on characteristics that can help distinguish genuine and manipulated speech.

These may include:

| Audio Characteristic | Purpose |
|---|---|
| Spectral Characteristics | Analyse frequency distribution and spectral patterns. |
| Prosodic Characteristics | Examine pitch, rhythm, pauses, and speaking patterns. |
| Phase Characteristics | Analyse signal-phase information. |
| Recording Characteristics | Consider recording-related noise and signal properties. |

**Step 4: Deepfake Classification**

The processed audio is passed through the audio detection model to generate a prediction.

**Step 5: Prediction Output**

The system returns the classification result through the web application.

### Audio Pipeline Architecture

```text
             Input Audio
                  |
           Audio Loading
                  |
          Preprocessing
                  |
       Audio Feature Analysis
                  |
          Trained Audio Model
                  |
             Classification
                  |
             Real / Fake
```

*Note: The audio characteristics listed above describe relevant audio-forensics concepts. They should not be interpreted as confirmed implemented feature branches unless verified against the actual audio model code.*

# 3. Web Application and Backend Integration

The project uses Flask to connect the frontend with the image and audio detection models.

### API Endpoints

| Endpoint | Description |
|---|---|
| `/api/predict/image` | Accepts an uploaded image and returns its prediction. |
| `/api/predict/audio` | Accepts an uploaded audio file and returns its prediction. |

### Application Workflow

1. The user uploads an image or audio recording.
2. The frontend sends the file to the Flask backend.
3. Flask identifies the requested detection module.
4. The corresponding preprocessing pipeline is executed.
5. The trained model performs classification.
6. The prediction is returned to the frontend.

# 4. Installation and Setup

### Prerequisites

- Python 3.9 or later
- pip
- Git

### Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd DeepTrust-AI
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install torch torchvision
pip install opencv-python librosa flask
```

Alternatively, if the repository contains a requirements file:

```bash
pip install -r requirements.txt
```

### Run the Application

Run the Flask backend using the project's main application file:

```bash
python app.py
```

The filename and model checkpoint paths should match the actual repository structure.

# 5. Project Contributions

My primary contribution focused on the image detection module, including:

- Image preprocessing and resizing.
- FFT-based feature extraction.
- Canny edge detection.
- ResNet18-based deep feature extraction.
- Laplacian-based feature extraction.
- Feature concatenation and fusion.
- Attention mechanism integration.
- MLP-based classification.
- Model training and performance evaluation.

The project also integrates a separate audio detection module and a Flask-based application for handling both image and audio predictions.

# 6. Future Enhancements

- Improve detection accuracy on unseen deepfake generation techniques.
- Expand image and audio training datasets.
- Improve robustness against compression and media-quality variations.
- Optimise inference speed.
- Explore more effective image-audio feature fusion.
- Improve generalisation across different recording environments and manipulation methods.

# 7. Disclaimer

DeepTrust AI is an academic project developed for educational and research purposes. Its predictions are model-generated assessments and should not be treated as definitive proof of media authenticity.

---

**DeepTrust AI – Detecting Digital Manipulation Through Multimodal Deep Learning.**
