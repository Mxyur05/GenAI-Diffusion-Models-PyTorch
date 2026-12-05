import argparse
import torch
from torchvision.utils import save_image

from diffusion.unet import ConditionalUNet
from diffusion.ddpm import GaussianDiffusion


def main():
    parser = argparse.ArgumentParser(description="Generate images from trained Conditional DDPM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--guidance-weight", type=float, default=2.0, help="Classifier-Free Guidance scale w")
    parser.add_argument("--rows", type=int, default=4, help="Number of samples per class")
    parser.add_argument("--output", type=str, default="assets/generated_grid.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    train_args = ckpt.get("args", {})
    timesteps = train_args.get("timesteps", 150)

    model = ConditionalUNet(T=timesteps, img_ch=1, img_size=28, down_chs=(64, 64, 128)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    diffusion = GaussianDiffusion(T=timesteps, n_classes=10, device=device)
    labels = torch.arange(10).repeat(args.rows)

    samples, snapshots = diffusion.sample_cfg(
        model, labels, guidance_weight=args.guidance_weight, capture_steps=10
    )
    save_image(samples, args.output, nrow=10, padding=2)
    print(f"Saved {len(samples)} generated samples to {args.output}")

    if snapshots:
        # Save reverse-diffusion progression strip for class 0
        progression = torch.stack([snap[0] for snap in snapshots])
        save_image(progression, "assets/denoising_progression.png", nrow=len(snapshots), padding=2)
        print("Saved denoising progression strip to assets/denoising_progression.png")


if __name__ == "__main__":
    main()
