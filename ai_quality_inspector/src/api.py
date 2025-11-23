"""FastAPI backend for anomaly detection service."""

import os
import io
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, List
import torch
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from models.autoencoder import ConvAutoencoder
from models.padim import PaDiM
from utils.data_loader import preprocess_image
from utils.visualization import generate_heatmap, overlay_heatmap
from utils.data_loader import MVTEC_CATEGORIES


# Configuration
DEFAULT_MODEL_DIR = Path("models/checkpoints")
DEFAULT_OUTPUT_DIR = Path("data/outputs")
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Initialize FastAPI app
app = FastAPI(
    title="AI Quality Inspector API",
    description="Anomaly detection API for industrial defect detection",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Response models
class InspectionResult(BaseModel):
    """Inspection result model."""
    defect: bool
    score: float
    anomaly_map_path: str
    processing_time_ms: float
    model: str
    category: str
    threshold: float
    timestamp: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: dict
    timestamp: str


class ModelInfo(BaseModel):
    """Model information."""
    name: str
    type: str
    category: str
    path: str


# Global model cache
model_cache = {}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_autoencoder_model(model_path: str) -> torch.nn.Module:
    """Load autoencoder model."""
    checkpoint = torch.load(model_path, map_location=device)
    model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model


def load_padim_model(model_path: str) -> PaDiM:
    """Load PaDiM model."""
    import pickle

    with open(model_path, 'rb') as f:
        state = pickle.load(f)

    model = PaDiM(
        backbone=state['backbone'],
        d_reduced=state['d_reduced'],
        image_size=state['image_size']
    )
    model = model.to(device)
    model.load(model_path)
    return model


def get_model(model_type: str, category: str, model_dir: Path = DEFAULT_MODEL_DIR):
    """Get or load model from cache."""
    cache_key = f"{model_type}_{category}"

    if cache_key not in model_cache:
        # Find model file
        if model_type == 'autoencoder':
            model_patterns = [
                model_dir / f"autoencoder_{category}.pth",
                model_dir / f"checkpoint_best.pth",
                model_dir / f"checkpoint_final.pth",
            ]
            model_path = None
            for pattern in model_patterns:
                if pattern.exists():
                    model_path = pattern
                    break

            if model_path is None:
                raise FileNotFoundError(f"No autoencoder model found for category: {category}")

            model_cache[cache_key] = load_autoencoder_model(str(model_path))

        elif model_type == 'padim':
            model_path = model_dir / f"padim_{category}.pkl"
            if not model_path.exists():
                raise FileNotFoundError(f"No PaDiM model found for category: {category}")

            model_cache[cache_key] = load_padim_model(str(model_path))

        else:
            raise ValueError(f"Unknown model type: {model_type}")

    return model_cache[cache_key]


@app.get("/", response_model=dict)
async def root():
    """Root endpoint."""
    return {
        "message": "AI Quality Inspector API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    models_loaded = {key: "loaded" for key in model_cache.keys()}

    return HealthResponse(
        status="healthy",
        models_loaded=models_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.get("/models", response_model=List[ModelInfo])
async def list_models(model_dir: str = str(DEFAULT_MODEL_DIR)):
    """List available models."""
    model_dir_path = Path(model_dir)
    models = []

    if not model_dir_path.exists():
        return models

    # Find autoencoder models
    for pth_file in model_dir_path.glob("*.pth"):
        name = pth_file.stem
        category = name.replace("autoencoder_", "").replace("checkpoint_", "")

        models.append(ModelInfo(
            name=name,
            type="autoencoder",
            category=category,
            path=str(pth_file)
        ))

    # Find PaDiM models
    for pkl_file in model_dir_path.glob("padim_*.pkl"):
        name = pkl_file.stem
        category = name.replace("padim_", "")

        models.append(ModelInfo(
            name=name,
            type="padim",
            category=category,
            path=str(pkl_file)
        ))

    return models


@app.post("/inspect", response_model=InspectionResult)
async def inspect_image(
    file: UploadFile = File(...),
    category: str = Form(...),
    model_type: str = Form(default="autoencoder"),
    threshold: float = Form(default=0.5),
    save_visualization: bool = Form(default=True)
):
    """
    Inspect an image for defects.

    Parameters:
    - file: Image file to inspect
    - category: Product category (e.g., 'bottle', 'cable')
    - model_type: Model to use ('autoencoder' or 'padim')
    - threshold: Anomaly score threshold for defect detection
    - save_visualization: Whether to save visualization

    Returns:
    - Inspection result with defect status and anomaly map
    """
    start_time = time.time()

    # Validate inputs
    if category not in MVTEC_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Choose from: {MVTEC_CATEGORIES}"
        )

    if model_type not in ['autoencoder', 'padim']:
        raise HTTPException(
            status_code=400,
            detail="Invalid model_type. Choose 'autoencoder' or 'padim'"
        )

    try:
        # Read uploaded image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Save temporary file
        temp_path = DEFAULT_OUTPUT_DIR / f"temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(temp_path), image)

        # Load model
        model = get_model(model_type, category)

        # Preprocess image
        image_tensor, original_image = preprocess_image(
            str(temp_path),
            image_size=(256, 256),
            return_original=True
        )
        image_tensor = image_tensor.to(device)

        # Run inference
        with torch.no_grad():
            if model_type == 'autoencoder':
                anomaly_score = model.compute_anomaly_score(image_tensor).item()
                anomaly_map = model.compute_anomaly_map(image_tensor).squeeze().cpu().numpy()
            elif model_type == 'padim':
                scores, anomaly_maps = model.predict(image_tensor, return_map=True)
                anomaly_score = scores[0].item()
                anomaly_map = anomaly_maps[0].cpu().numpy()

        # Determine if defect
        is_defect = anomaly_score > threshold

        # Generate visualization
        anomaly_map_path = ""
        if save_visualization:
            # Convert image to RGB
            original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Resize anomaly map
            if original_rgb.shape[:2] != anomaly_map.shape:
                anomaly_map_resized = cv2.resize(
                    anomaly_map,
                    (original_rgb.shape[1], original_rgb.shape[0])
                )
            else:
                anomaly_map_resized = anomaly_map

            # Generate heatmap
            heatmap = generate_heatmap(anomaly_map_resized, normalize=True)

            # Create overlay
            overlayed = overlay_heatmap(original_rgb, heatmap, alpha=0.5)

            # Save visualization
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S%f')
            output_filename = f"heatmap_{category}_{timestamp}.png"
            anomaly_map_path = str(DEFAULT_OUTPUT_DIR / output_filename)

            overlayed_bgr = cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR)
            cv2.imwrite(anomaly_map_path, overlayed_bgr)

        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000

        # Return result
        return InspectionResult(
            defect=is_defect,
            score=anomaly_score,
            anomaly_map_path=anomaly_map_path,
            processing_time_ms=processing_time,
            model=model_type,
            category=category,
            threshold=threshold,
            timestamp=datetime.now().isoformat()
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/visualization/{filename}")
async def get_visualization(filename: str):
    """Retrieve a generated visualization."""
    file_path = DEFAULT_OUTPUT_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(file_path)


@app.delete("/visualization/{filename}")
async def delete_visualization(filename: str):
    """Delete a visualization file."""
    file_path = DEFAULT_OUTPUT_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    file_path.unlink()
    return {"message": f"File {filename} deleted successfully"}


@app.post("/preload_model")
async def preload_model(model_type: str, category: str):
    """Preload a model into cache."""
    try:
        model = get_model(model_type, category)
        return {
            "message": f"Model {model_type}_{category} loaded successfully",
            "device": str(device)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Run AI Quality Inspector API')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=8000, help='Port number')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    parser.add_argument('--model_dir', type=str, default=str(DEFAULT_MODEL_DIR),
                       help='Directory containing model checkpoints')

    args = parser.parse_args()

    # Update model directory if specified
    if args.model_dir:
        DEFAULT_MODEL_DIR = Path(args.model_dir)

    print(f"Starting API server on {args.host}:{args.port}")
    print(f"Device: {device}")
    print(f"Model directory: {DEFAULT_MODEL_DIR}")
    print(f"Output directory: {DEFAULT_OUTPUT_DIR}")
    print(f"\nAPI Documentation: http://{args.host}:{args.port}/docs")

    uvicorn.run(
        "api:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload
    )
