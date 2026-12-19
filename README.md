

https://github.com/user-attachments/assets/abdca7db-e78a-447b-9811-6efeaf0d6cbc

# Conditional Denoising Diffusion Probabilistic Model (DDPM) in PyTorch

A standalone PyTorch implementation of a **Conditional Denoising Diffusion Probabilistic Model (DDPM)** featuring a custom **U-Net noise predictor**, **Sinusoidal Timestep Embeddings**, **Context Dropout**, and **Classifier-Free Diffusion Guidance (CFG)** for class-conditioned image synthesis.

---

## NVIDIA DLI Certification & Key Learnings


- **Credential:** NVIDIA Deep Learning Institute (DLI) Certificate of Competency — *Generative AI with Diffusion Models* (Issued March 14, 2026)
- **Credential ID:** `TTLgT1FWTCu57Ig0N80uGA` — [Verify on NVIDIA DLI](https://learn.nvidia.com/certificates?id=TTLgT1FWTCu57Ig0N80uGA)


![NVIDIA DLI Certificate - Generative AI with Diffusion Models](assets/Certificate_of_Competency.png)


### What I Learned & Implemented
- **Forward & Reverse Diffusion Math:** Implemented linear $\beta$-schedule noising ($q(x_t \mid x_0)$) using cumulative products ($\bar{\alpha}_t$) and iterative reverse denoising from pure Gaussian noise.
- **Conditioned U-Net Architecture:** Built a U-Net noise predictor ($\epsilon_\theta(x_t, t, c)$) combining `GroupNorm`, `GELU` residual blocks, pixel-rearrange downsampling (`einops`), sinusoidal timestep embeddings, and one-hot class conditioning.
- **Classifier-Free Diffusion Guidance (CFG):** Trained with random context dropout ($p = 0.1$) to blend conditional and unconditional noise predictions at inference via guidance weight $w$.
- **Graded Assessment Benchmark:** Passed NVIDIA's automated classifier evaluation (95% threshold) with **100.0% accuracy** across all 10 classes before re-engineering the pipeline into standalone, dependency-clean Python scripts (`diffusion/unet.py`, `diffusion/ddpm.py`, `train.py`, `sample.py`).

---

## Architecture & Diffusion Pipeline

- **Forward Diffusion ($q(x_t \mid x_0)$):** Corrupts $28 \times 28$ images over $T = 150$ linear $\beta$-schedule steps ($\beta \in [10^{-4}, 0.02]$) into Gaussian noise.
- **Conditional U-Net Noise Predictor ($\epsilon_\theta(x_t, t, c)$):** Encoder-decoder network (`64 -> 64 -> 128` channels) with `ResidualConvBlock`, `GELUConvBlock`, `GroupNorm`, pixel-rearrange downsampling, sinusoidal timestep embeddings, and class context embeddings.
- **Classifier-Free Guidance (CFG):** Combines conditional and unconditional noise estimates at sampling time via $\tilde{\epsilon}_\theta = \epsilon_\theta(x_t, t, \emptyset) + w \cdot (\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \emptyset))$.

---

## Quick Start

```bash
git clone https://github.com/Mxyur05/GenAI-Diffusion-Models-PyTorch.git
cd GenAI-Diffusion-Models-PyTorch
pip install -r requirements.txt

# Train on Fashion-MNIST (10 epochs)
python train.py --dataset fashion_mnist --epochs 10 --guidance-weight 2.0

# Generate sample grid & reverse-denoising progression
python sample.py --checkpoint checkpoints/ddpm_fashion_mnist.pt --guidance-weight 2.5
```

---

## Generated Results (Fashion-MNIST, 10 Epochs)

Trained on `Fashion-MNIST` ($T = 150$, $\text{lr} = 10^{-3}$, guidance scale $w = 2.5$), reducing average MSE noise prediction loss from **0.09737** (Epoch 1) to **0.05537** (Epoch 10):

### Class-Conditioned Sample Grid (4 Samples × 10 Classes)
![Generated Fashion-MNIST Grid](assets/generated_grid.png)

### Reverse Denoising Progression ($t = 150 \rightarrow 0$)
![Reverse Denoising Progression](assets/denoising_progression.png)

---

## License

Source code in this repository is licensed under the [MIT License](LICENSE). The NVIDIA DLI Certificate of Competency image (assets/Certificate_of_Competency.*) is a personal credential belonging to Mayur Bipin Mishra and is excluded from reuse or redistribution.
