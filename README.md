# GenAI Assignment 04 — Diffusion Models (DDPM)

Diffusion-based generative model (DDPM) implemented from scratch in base PyTorch
for high-resolution image generation and reconstruction.

## Project Structure

```
.
├── ddpm_assignment.ipynb      # Main notebook (Kaggle T4x2)
├── app.py                     # Gradio app for interactive sampling
├── requirements.txt           # Python dependencies
├── checkpoints/               # Trained model weights (.pt)
├── logs/                      # Training loss plots / metrics
├── results/                   # Generated images, reconstructions
└── GenAI_Assignment04_Instructions.md
```

## Dataset

CelebA-HQ 256x256 — https://www.kaggle.com/datasets/denislukovnikov/celebahq256-images-only

## Pipeline

1. **Forward process** — fixed linear/cosine noise schedule (T = 300 timesteps).
2. **Reverse process** — simplified U-Net (64 → 128 → 256 channels) with sinusoidal
   timestep embeddings and residual blocks predicts the added noise.
3. **Training** — MSE between predicted and true noise, AdamW, mixed precision (AMP).
4. **Sampling** — ancestral sampling from pure Gaussian noise.
5. **Reconstruction** — start from noised target, run reverse diffusion.

## How to Run

### Notebook (Kaggle)
1. Upload `ddpm_assignment.ipynb` to Kaggle.
2. Attach the CelebA-HQ dataset.
3. Set accelerator: GPU T4 x2.
4. Run all cells.

### Gradio App (local)
```bash
pip install -r requirements.txt
python app.py
```

## Evaluation

Quantitative metrics computed in the notebook:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)

## Notes

- No pretrained diffusion pipelines (HuggingFace Diffusers, etc.) used.
- Implementation uses base `torch.nn` layers only.
