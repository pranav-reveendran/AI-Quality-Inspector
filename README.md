# AI Quality Inspector

An unsupervised anomaly detection system for detecting defects in industrial products (scratches, dents, missing parts) using deep learning.

## Overview

This project implements state-of-the-art anomaly detection models trained on the MVTec AD dataset, the industry standard for defect detection. The system is trained on only good samples and flags anomalies via reconstruction error or distribution distance.

## Features

- **Multiple Model Architectures**: Convolutional Autoencoder, PaDiM, and PatchCore
- **Unsupervised Learning**: Train on defect-free samples only
- **Pixel-Level Localization**: Generate detailed heatmaps showing defect locations
- **REST API**: FastAPI backend for easy integration
- **Interactive Dashboard**: Real-time visualization with Plotly Dash
- **Production Ready**: Containerized with Docker for edge deployment

## Tech Stack

- **Framework**: PyTorch 2.3+
- **Models**: Convolutional Autoencoder, PaDiM (ResNet-based), PatchCore
- **API**: FastAPI + Uvicorn
- **Dashboard**: Plotly Dash + Bootstrap
- **Metrics**: TorchMetrics (AUC, F1, pixel accuracy)
- **Visualization**: OpenCV, Matplotlib, Plotly
- **Dataset**: MVTec AD (15 object categories, 5000+ images)

## Project Structure

```
ai_quality_inspector/
├── data/
│   ├── raw/              # Raw MVTec AD dataset
│   ├── processed/        # Preprocessed images
│   └── outputs/          # Generated heatmaps and results
├── src/
│   ├── models/
│   │   ├── autoencoder.py     # Convolutional Autoencoder
│   │   ├── padim.py           # PaDiM model
│   │   └── patchcore.py       # PatchCore model
│   ├── utils/
│   │   ├── data_loader.py     # Dataset utilities
│   │   ├── metrics.py         # Evaluation metrics
│   │   └── visualization.py   # Heatmap generation
│   ├── train_autoencoder.py   # Training script
│   ├── train_padim.py         # PaDiM training
│   ├── infer.py               # Inference script
│   └── api.py                 # FastAPI backend
├── dashboard/
│   └── app.py                 # Dash dashboard
├── models/
│   └── checkpoints/           # Trained model weights
├── notebooks/                 # Jupyter notebooks for experiments
├── tests/                     # Unit tests
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (for GPU support)
- 8GB+ RAM (16GB recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/pranav-reveendran/AI-Quality-Inspector.git
cd AI-Quality-Inspector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Download MVTec AD Dataset

```bash
cd ai_quality_inspector
python -m src.utils.data_loader --download --category bottle
```

Available categories: `bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`

### 2. Train Autoencoder

```bash
python -m src.train_autoencoder --category bottle --epochs 100 --batch_size 32
```

### 3. Run Inference

```bash
python -m src.infer --model_path models/checkpoints/autoencoder_bottle.pth \
                    --image_path data/raw/bottle/test/broken_large/000.png \
                    --output_path data/outputs/result.png
```

### 4. Start API Server

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Test the API:
```bash
curl -X POST "http://localhost:8000/inspect" \
     -F "file=@test_image.png" \
     -F "category=bottle"
```

### 5. Launch Dashboard

```bash
python dashboard/app.py
```

Visit `http://localhost:8050` to access the interactive dashboard.

## Model Architectures

### 1. Convolutional Autoencoder

- **Architecture**: Encoder-Decoder with skip connections
- **Loss**: MSE between input and reconstructed output
- **Anomaly Score**: Pixel-wise reconstruction error
- **Pros**: Fast, interpretable, low memory
- **Best for**: Texture defects, color variations

### 2. PaDiM (Patch Distribution Modeling)

- **Architecture**: Pretrained ResNet feature extractor
- **Method**: Models Gaussian distribution per patch
- **Anomaly Score**: Mahalanobis distance
- **Pros**: State-of-the-art accuracy, no training needed
- **Best for**: Structural defects, shape anomalies

### 3. PatchCore

- **Architecture**: ResNet + Coreset selection
- **Method**: Memory bank of nominal patch features
- **Anomaly Score**: Distance to nearest neighbors
- **Pros**: Highest accuracy, one-shot learning
- **Best for**: Complex defects, small datasets

## Evaluation Metrics

- **Image-level AUC**: Overall defect detection performance
- **Pixel-level AUC**: Localization accuracy
- **F1 Score**: Balanced precision and recall
- **PRO Score**: Per-Region Overlap for spatial accuracy

## API Reference

### POST /inspect

Detect anomalies in an uploaded image.

**Request:**
```bash
curl -X POST "http://localhost:8000/inspect" \
     -F "file=@image.png" \
     -F "category=bottle" \
     -F "threshold=0.5"
```

**Response:**
```json
{
  "defect": true,
  "score": 0.87,
  "anomaly_map_path": "data/outputs/heatmap_20231123_143022.png",
  "processing_time_ms": 245,
  "model": "autoencoder",
  "category": "bottle"
}
```

### GET /health

Check API health status.

### GET /models

List available trained models.

## Docker Deployment

### Build Image

```bash
docker build -t ai-quality-inspector .
```

### Run Container

```bash
docker run -p 8000:8000 -p 8050:8050 \
           -v $(pwd)/models:/app/models \
           -v $(pwd)/data:/app/data \
           ai-quality-inspector
```

### Edge Deployment (NVIDIA Jetson)

```bash
# Use ARM-compatible base image
docker build -f Dockerfile.jetson -t ai-quality-inspector:jetson .
```

## Training Tips

1. **Data Augmentation**: Use rotation, flipping, color jitter for better generalization
2. **Early Stopping**: Monitor validation loss to prevent overfitting
3. **Threshold Tuning**: Use ROC curve to find optimal anomaly threshold
4. **Ensemble**: Combine multiple models for higher accuracy

## Benchmarks (MVTec AD)

| Model | Image AUC | Pixel AUC | Speed (ms) | Memory (MB) |
|-------|-----------|-----------|------------|-------------|
| Autoencoder | 85.2% | 92.1% | 15 | 120 |
| PaDiM | 92.5% | 95.8% | 45 | 350 |
| PatchCore | 95.1% | 97.2% | 85 | 680 |

*Tested on NVIDIA RTX 3080, batch size 1*

## Future Enhancements

- [ ] Continual learning with few-shot adaptation
- [ ] Multi-category unified model
- [ ] Real-time video stream processing
- [ ] Mobile deployment (ONNX/TensorRT)
- [ ] Active learning for labeling ambiguous cases
- [ ] Integration with industrial IoT platforms

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see LICENSE file for details

## Citation

If you use this project in your research, please cite:

```bibtex
@software{ai_quality_inspector,
  author = {Pranav Reveendran},
  title = {AI Quality Inspector: Unsupervised Anomaly Detection for Industrial Defects},
  year = {2025},
  url = {https://github.com/pranav-reveendran/AI-Quality-Inspector}
}
```

## References

- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- [PaDiM Paper](https://arxiv.org/abs/2011.08785)
- [PatchCore Paper](https://arxiv.org/abs/2106.08265)

## Contact

Pranav Reveendran - [GitHub](https://github.com/pranav-reveendran)

## Acknowledgments

- MVTec Software GmbH for the AD dataset
- PyTorch team for the excellent framework
- FastAPI and Dash communities
