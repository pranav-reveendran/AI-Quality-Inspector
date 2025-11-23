#!/bin/bash
# Quick Start Script for AI Quality Inspector

set -e  # Exit on error

echo "========================================="
echo "AI Quality Inspector - Quick Start"
echo "========================================="
echo ""

# Configuration
CATEGORY="bottle"
DATA_DIR="data/raw/mvtec_anomaly_detection"
MODEL_DIR="models/checkpoints"

# Step 1: Setup
echo "Step 1: Setting up environment..."
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt

echo ""

# Step 2: Download dataset (optional)
echo "Step 2: Download MVTec AD dataset..."
read -p "Do you want to download the dataset? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading dataset for category: $CATEGORY"
    cd ai_quality_inspector
    python -m src.utils.data_loader --download --category $CATEGORY --data_dir ../$DATA_DIR
    cd ..
else
    echo "Skipping dataset download. Make sure you have the dataset at: $DATA_DIR"
fi

echo ""

# Step 3: Train Autoencoder
echo "Step 3: Training Autoencoder..."
read -p "Do you want to train the autoencoder? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Training autoencoder for category: $CATEGORY"
    cd ai_quality_inspector
    python -m src.train_autoencoder \
        --data_dir ../$DATA_DIR \
        --category $CATEGORY \
        --epochs 50 \
        --batch_size 16 \
        --output_dir ../models/experiments
    cd ..

    # Copy best model to checkpoints
    echo "Copying best model to checkpoints..."
    mkdir -p $MODEL_DIR
    LATEST_EXP=$(ls -t models/experiments | head -1)
    cp models/experiments/$LATEST_EXP/checkpoints/checkpoint_best.pth \
       $MODEL_DIR/autoencoder_$CATEGORY.pth
    echo "Model saved to: $MODEL_DIR/autoencoder_$CATEGORY.pth"
else
    echo "Skipping training."
fi

echo ""

# Step 4: Run Inference
echo "Step 4: Running inference on a test image..."
read -p "Do you want to run inference? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    # Find a test image
    TEST_IMAGE=$(find $DATA_DIR/$CATEGORY/test -name "*.png" | head -1)

    if [ -z "$TEST_IMAGE" ]; then
        echo "No test images found. Skipping inference."
    else
        echo "Testing with image: $TEST_IMAGE"
        mkdir -p data/outputs

        cd ai_quality_inspector
        python -m src.infer \
            --model_path ../$MODEL_DIR/autoencoder_$CATEGORY.pth \
            --model_type autoencoder \
            --image_path ../$TEST_IMAGE \
            --output_path ../data/outputs/result.png \
            --save_separate \
            --save_json
        cd ..

        echo "Results saved to: data/outputs/"
    fi
fi

echo ""

# Step 5: Start API
echo "Step 5: Starting API server..."
read -p "Do you want to start the API server? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Starting API on http://localhost:8000"
    echo "API docs available at: http://localhost:8000/docs"
    echo "Press Ctrl+C to stop"
    cd ai_quality_inspector
    python -m src.api --host 0.0.0.0 --port 8000
    cd ..
fi

echo ""
echo "========================================="
echo "Quick Start Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. API: python -m ai_quality_inspector.src.api"
echo "2. Dashboard: python ai_quality_inspector/dashboard/app.py"
echo "3. Evaluate: python -m ai_quality_inspector.src.evaluate --model_path $MODEL_DIR/autoencoder_$CATEGORY.pth --model_type autoencoder --category $CATEGORY"
echo ""
