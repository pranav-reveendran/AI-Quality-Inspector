# AI Quality Inspector

Visual inspection for scratches, dents, and other defects, trained mostly on images of good parts. Labeled defect sets are expensive. Anomaly detection learns what "normal" looks like and flags the rest.

```mermaid
flowchart LR
  G["Images of good parts"] --> M["Unsupervised anomaly model"]
  N["New frame from the line"] --> M
  M --> H{"Looks like the normal set?"}
  H -->|yes| P["Pass"]
  H -->|no| F["Flag for a person"]
```

## What the system is for

A person at the end of a line is consistent until they are tired. A classifier trained on a few hundred labeled scratches overfits those scratches and misses the next kind. Training on the normal class keeps the door open for defects you have not named yet.

The repository is the prototype of that loop: load a folder of good images, fit the normality model, score a held-out mix, and show the frames that landed far from normal.

## How a frame is judged

```mermaid
sequenceDiagram
  participant Line
  participant Model
  participant Operator
  Line->>Model: RGB frame
  Model->>Model: Distance from the learned normal set
  alt Within the normal band
    Model->>Line: Pass
  else Outside the band
    Model->>Operator: Heatmap and a flag
  end
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Follow the training script in the repository root after install. The output you want from a demo is a short list of flagged frames, not a single accuracy number. Accuracy is easy to inflate when almost every part is good.

## What this signals

Computer vision for a factory constraint: few labels, a high cost for a miss, and a human still in the loop for the flag.
