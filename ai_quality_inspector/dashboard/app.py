"""Interactive dashboard for AI Quality Inspector using Dash."""

import os
import sys
import base64
import io
from pathlib import Path
from datetime import datetime
import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
from PIL import Image
import plotly.graph_objects as go
import numpy as np
import torch
import cv2

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.autoencoder import ConvAutoencoder
from src.models.padim import PaDiM
from src.utils.data_loader import preprocess_image, MVTEC_CATEGORIES
from src.utils.visualization import generate_heatmap, overlay_heatmap


# Configuration
MODEL_DIR = Path("models/checkpoints")
OUTPUT_DIR = Path("data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model cache
model_cache = {}


def load_model(model_type: str, category: str):
    """Load model from cache or disk."""
    cache_key = f"{model_type}_{category}"

    if cache_key not in model_cache:
        if model_type == 'autoencoder':
            model_path = MODEL_DIR / f"autoencoder_{category}.pth"
            if not model_path.exists():
                model_path = MODEL_DIR / "checkpoint_best.pth"

            if not model_path.exists():
                return None

            checkpoint = torch.load(model_path, map_location=device)
            model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()

        elif model_type == 'padim':
            model_path = MODEL_DIR / f"padim_{category}.pkl"
            if not model_path.exists():
                return None

            import pickle
            with open(model_path, 'rb') as f:
                state = pickle.load(f)

            model = PaDiM(
                backbone=state['backbone'],
                d_reduced=state['d_reduced'],
                image_size=state['image_size']
            )
            model = model.to(device)
            model.load(str(model_path))

        else:
            return None

        model_cache[cache_key] = model

    return model_cache[cache_key]


# Initialize Dash app with Bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="AI Quality Inspector"
)

# Define layout
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H1("AI Quality Inspector", className="text-center mb-4"),
            html.P(
                "Upload an image to detect manufacturing defects using unsupervised anomaly detection",
                className="text-center text-muted mb-4"
            )
        ])
    ]),

    # Controls
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Configuration")),
                dbc.CardBody([
                    # Category selection
                    html.Label("Product Category:", className="fw-bold"),
                    dcc.Dropdown(
                        id='category-dropdown',
                        options=[{'label': cat.capitalize(), 'value': cat}
                                for cat in MVTEC_CATEGORIES],
                        value='bottle',
                        clearable=False,
                        className="mb-3"
                    ),

                    # Model selection
                    html.Label("Model Type:", className="fw-bold"),
                    dcc.Dropdown(
                        id='model-dropdown',
                        options=[
                            {'label': 'Autoencoder', 'value': 'autoencoder'},
                            {'label': 'PaDiM', 'value': 'padim'},
                        ],
                        value='autoencoder',
                        clearable=False,
                        className="mb-3"
                    ),

                    # Threshold slider
                    html.Label("Anomaly Threshold:", className="fw-bold"),
                    dcc.Slider(
                        id='threshold-slider',
                        min=0.0,
                        max=1.0,
                        step=0.05,
                        value=0.5,
                        marks={i/10: f'{i/10:.1f}' for i in range(0, 11, 2)},
                        tooltip={"placement": "bottom", "always_visible": True},
                        className="mb-3"
                    ),

                    # Upload component
                    html.Label("Upload Image:", className="fw-bold"),
                    dcc.Upload(
                        id='upload-image',
                        children=html.Div([
                            'Drag and Drop or ',
                            html.A('Select Image', className="text-primary")
                        ]),
                        style={
                            'width': '100%',
                            'height': '60px',
                            'lineHeight': '60px',
                            'borderWidth': '2px',
                            'borderStyle': 'dashed',
                            'borderRadius': '5px',
                            'textAlign': 'center',
                            'margin': '10px 0'
                        },
                        multiple=False
                    ),

                    # Inspect button
                    dbc.Button(
                        "Inspect Image",
                        id='inspect-button',
                        color="primary",
                        className="w-100 mt-3",
                        size="lg"
                    ),
                ])
            ])
        ], width=12, md=4),

        # Results
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Results")),
                dbc.CardBody([
                    # Loading spinner
                    dcc.Loading(
                        id="loading",
                        type="default",
                        children=[
                            html.Div(id='result-container')
                        ]
                    )
                ])
            ])
        ], width=12, md=8)
    ], className="mb-4"),

    # Visualization
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Visualization")),
                dbc.CardBody([
                    dcc.Loading(
                        id="loading-viz",
                        type="default",
                        children=[
                            html.Div(id='visualization-container')
                        ]
                    )
                ])
            ])
        ])
    ]),

    # Footer
    dbc.Row([
        dbc.Col([
            html.Hr(),
            html.P(
                f"AI Quality Inspector v1.0.0 | Device: {device}",
                className="text-center text-muted"
            )
        ])
    ], className="mt-4")

], fluid=True, className="p-4")


# Callback for image inspection
@app.callback(
    [Output('result-container', 'children'),
     Output('visualization-container', 'children')],
    [Input('inspect-button', 'n_clicks')],
    [State('upload-image', 'contents'),
     State('category-dropdown', 'value'),
     State('model-dropdown', 'value'),
     State('threshold-slider', 'value')]
)
def inspect_image(n_clicks, contents, category, model_type, threshold):
    """Process uploaded image and display results."""
    if n_clicks is None or contents is None:
        return (
            html.Div("Upload an image and click 'Inspect Image' to begin",
                    className="text-muted text-center"),
            html.Div()
        )

    try:
        # Decode image
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)

        # Convert to numpy array
        nparr = np.frombuffer(decoded, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return (
                dbc.Alert("Error: Invalid image file", color="danger"),
                html.Div()
            )

        # Save temporary file
        temp_path = OUTPUT_DIR / f"temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(temp_path), image)

        # Load model
        model = load_model(model_type, category)

        if model is None:
            return (
                dbc.Alert(
                    f"Error: Model not found for {model_type} - {category}. "
                    "Please train the model first.",
                    color="danger"
                ),
                html.Div()
            )

        # Preprocess image
        image_tensor, _ = preprocess_image(
            str(temp_path),
            image_size=(256, 256),
            return_original=True
        )
        image_tensor = image_tensor.to(device)

        # Run inference
        start_time = datetime.now()
        with torch.no_grad():
            if model_type == 'autoencoder':
                anomaly_score = model.compute_anomaly_score(image_tensor).item()
                anomaly_map = model.compute_anomaly_map(image_tensor).squeeze().cpu().numpy()
            elif model_type == 'padim':
                scores, anomaly_maps = model.predict(image_tensor, return_map=True)
                anomaly_score = scores[0].item()
                anomaly_map = anomaly_maps[0].cpu().numpy()

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        # Determine if defect
        is_defect = anomaly_score > threshold

        # Generate visualization
        original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize anomaly map
        if original_rgb.shape[:2] != anomaly_map.shape:
            anomaly_map_resized = cv2.resize(
                anomaly_map,
                (original_rgb.shape[1], original_rgb.shape[0])
            )
        else:
            anomaly_map_resized = anomaly_map

        # Generate heatmap and overlay
        heatmap = generate_heatmap(anomaly_map_resized, normalize=True)
        overlayed = overlay_heatmap(original_rgb, heatmap, alpha=0.5)

        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()

        # Create result card
        result_color = "danger" if is_defect else "success"
        result_text = "DEFECT DETECTED" if is_defect else "NO DEFECT"

        result_card = dbc.Card([
            dbc.CardBody([
                html.H3(result_text, className=f"text-{result_color} text-center mb-3"),
                dbc.Row([
                    dbc.Col([
                        html.P([
                            html.Strong("Anomaly Score: "),
                            f"{anomaly_score:.4f}"
                        ]),
                        html.P([
                            html.Strong("Threshold: "),
                            f"{threshold:.2f}"
                        ]),
                    ], width=6),
                    dbc.Col([
                        html.P([
                            html.Strong("Category: "),
                            category.capitalize()
                        ]),
                        html.P([
                            html.Strong("Processing Time: "),
                            f"{processing_time:.1f} ms"
                        ]),
                    ], width=6)
                ]),
                dbc.Progress(
                    value=anomaly_score * 100,
                    label=f"{anomaly_score:.2%}",
                    color=result_color,
                    className="mb-3",
                    style={"height": "30px"}
                )
            ])
        ], color=result_color, outline=True)

        # Create visualization
        fig = go.Figure()

        # Add images as subplots using plotly
        from plotly.subplots import make_subplots

        viz_fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Original Image', 'Anomaly Heatmap', 'Overlay'),
            horizontal_spacing=0.02
        )

        # Original image
        viz_fig.add_trace(
            go.Image(z=original_rgb),
            row=1, col=1
        )

        # Heatmap
        viz_fig.add_trace(
            go.Image(z=heatmap),
            row=1, col=2
        )

        # Overlay
        viz_fig.add_trace(
            go.Image(z=overlayed),
            row=1, col=3
        )

        # Update layout
        viz_fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
        viz_fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
        viz_fig.update_layout(
            height=400,
            showlegend=False,
            margin=dict(l=0, r=0, t=40, b=0)
        )

        visualization = dcc.Graph(figure=viz_fig, config={'displayModeBar': False})

        return result_card, visualization

    except Exception as e:
        return (
            dbc.Alert(f"Error processing image: {str(e)}", color="danger"),
            html.Div()
        )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run AI Quality Inspector Dashboard')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=8050, help='Port number')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--model_dir', type=str, default=str(MODEL_DIR),
                       help='Directory containing model checkpoints')

    args = parser.parse_args()

    # Update model directory if specified
    if args.model_dir:
        MODEL_DIR = Path(args.model_dir)

    print(f"Starting dashboard on {args.host}:{args.port}")
    print(f"Device: {device}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"\nDashboard URL: http://{args.host}:{args.port}")

    app.run_server(host=args.host, port=args.port, debug=args.debug)
