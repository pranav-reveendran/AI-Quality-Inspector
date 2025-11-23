# Quick Start Guide

Get started with AI Quality Inspector in 5 minutes!

## Prerequisites

- Python 3.8+
- 8GB+ RAM (16GB recommended)
- CUDA 11.8+ (optional, for GPU acceleration)

## Installation

### 1. Clone and Setup

```bash
git clone https://github.com/pranav-reveendran/AI-Quality-Inspector.git
cd AI-Quality-Inspector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
cd ai_quality_inspector
python -m src.utils.data_loader --download --category bottle --data_dir ../data/raw
cd ..
```

This downloads the MVTec AD "bottle" category (~200MB). Available categories:
- `bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`
- `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`

### 3. Train a Model

#### Option A: Autoencoder (Fast, 10-15 min on GPU)

```bash
cd ai_quality_inspector
python -m src.train_autoencoder \
    --category bottle \
    --epochs 50 \
    --batch_size 16 \
    --output_dir ../models/experiments
cd ..
```

Copy the trained model:
```bash
mkdir -p models/checkpoints
cp models/experiments/bottle_*/checkpoints/checkpoint_best.pth \
   models/checkpoints/autoencoder_bottle.pth
```

#### Option B: PaDiM (No training needed, ~5 min)

```bash
cd ai_quality_inspector
python -m src.train_padim \
    --category bottle \
    --backbone resnet18 \
    --output_dir ../models/checkpoints
cd ..
```

## Usage

### 1. Single Image Inference

```bash
cd ai_quality_inspector
python -m src.infer \
    --model_path ../models/checkpoints/autoencoder_bottle.pth \
    --model_type autoencoder \
    --image_path ../data/raw/mvtec_anomaly_detection/bottle/test/broken_large/000.png \
    --output_path ../data/outputs/result.png \
    --save_separate
cd ..
```

Results saved to `data/outputs/`:
- `result_overlay.png` - Overlay visualization
- `result_heatmap.png` - Anomaly heatmap
- `result_combined.png` - Side-by-side comparison
- `result_results.json` - Detection results

### 2. Evaluate on Test Set

```bash
cd ai_quality_inspector
python -m src.evaluate \
    --model_path ../models/checkpoints/autoencoder_bottle.pth \
    --model_type autoencoder \
    --category bottle \
    --output_dir ../models/evaluation
cd ..
```

Outputs:
- Image-level metrics (AUC-ROC, F1, etc.)
- Pixel-level metrics
- ROC and PR curves
- Score distribution plots

### 3. Start API Server

```bash
cd ai_quality_inspector
python -m src.api --host 0.0.0.0 --port 8000
cd ..
```

Access API docs at: http://localhost:8000/docs

Test with curl:
```bash
curl -X POST "http://localhost:8000/inspect" \
     -F "file=@test_image.png" \
     -F "category=bottle" \
     -F "model_type=autoencoder"
```

### 4. Launch Dashboard

```bash
python ai_quality_inspector/dashboard/app.py
```

Access dashboard at: http://localhost:8050

Features:
- Upload images via drag-and-drop
- Real-time defect detection
- Interactive visualizations
- Adjustable threshold

## Docker Deployment

### Build and Run

```bash
# Build image
docker build -t ai-quality-inspector .

# Run API
docker run -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    -v $(pwd)/data:/app/data \
    ai-quality-inspector

# Or use docker-compose
docker-compose up
```

Services:
- API: http://localhost:8000
- Dashboard: http://localhost:8050

## Example Results

### Bottle Category

| Metric | Autoencoder | PaDiM |
|--------|-------------|-------|
| Image AUC | 85.2% | 92.5% |
| Pixel AUC | 92.1% | 95.8% |
| Speed (ms) | 15 | 45 |

## Next Steps

1. **Try Different Categories**
   ```bash
   python -m ai_quality_inspector.src.train_autoencoder --category cable --epochs 50
   ```

2. **Compare Models**
   - Train both Autoencoder and PaDiM
   - Compare metrics and speed
   - Choose based on your requirements

3. **Integrate with Your System**
   - Use REST API for microservices
   - Embed in manufacturing pipeline
   - Deploy on edge devices (Jetson)

4. **Fine-tune Parameters**
   - Adjust threshold for precision/recall tradeoff
   - Tune model architecture
   - Optimize for your hardware

## Troubleshooting

### Out of Memory
- Reduce batch size: `--batch_size 8`
- Use CPU: Remove `--cuda` flag
- Use smaller model: `--base_channels 16`

### Slow Training
- Enable GPU acceleration
- Reduce epochs: `--epochs 30`
- Use smaller image size: `--image_size 128`

### Model Not Found
- Check model path in `models/checkpoints/`
- Ensure training completed successfully
- Copy checkpoint to correct location

## Support

- **Documentation**: See [README.md](README.md)
- **Examples**: Check `examples/` directory
- **Issues**: Report at GitHub Issues

## Resources

- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- [PaDiM Paper](https://arxiv.org/abs/2011.08785)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
