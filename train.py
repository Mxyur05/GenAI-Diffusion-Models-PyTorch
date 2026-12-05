import argparse
import os
import torch
from torch.optim import Adam
from torch.utils.data import ConcatDataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion.unet import ConditionalUNet
from diffusion.ddpm import GaussianDiffusion


def get_dataloader(dataset_name: str, img_size: int, batch_size: int) -> DataLoader:
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    ds_cls = (
        torchvision.datasets.FashionMNIST
        if dataset_name == "fashion_mnist"
        else torchvision.datasets.MNIST
    )
    train_ds = ds_cls("./data", train=True, download=True, transform=transform)
    test_ds = ds_cls("./data", train=False, download=True, transform=transform)
    full_ds = ConcatDataset([train_ds, test_ds])
    return DataLoader(full_ds, batch_size=batch_size, shuffle=True, drop_last=True)


def main():
    parser = argparse.ArgumentParser(description="Train Conditional DDPM in PyTorch")
    parser.add_argument("--dataset", type=str, default="fashion_mnist", choices=["fashion_mnist", "mnist"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--timesteps", type=int, default=150)
    parser.add_argument("--guidance-weight", type=float, default=2.0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Conditional DDPM on {args.dataset} using device: {device}")

    img_ch, img_size, n_classes = 1, 28, 10
    dataloader = get_dataloader(args.dataset, img_size, args.batch_size)

    model = ConditionalUNet(
        T=args.timesteps,
        img_ch=img_ch,
        img_size=img_size,
        down_chs=(64, 64, 128),
        t_embed_dim=8,
        c_embed_dim=n_classes,
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    diffusion = GaussianDiffusion(T=args.timesteps, n_classes=n_classes, device=device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = diffusion.compute_loss(model, x, y, drop_prob=0.1)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(mse_loss=f"{loss.item():.4f}")

        avg_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch} complete | Avg MSE Loss: {avg_loss:.5f}")

        # Generate 4 rows x 10 classes preview grid
        sample_labels = torch.arange(n_classes).repeat(4)
        samples, _ = diffusion.sample_cfg(
            model, sample_labels, guidance_weight=args.guidance_weight, img_ch=img_ch, img_size=img_size
        )
        save_image(samples, "assets/generated_grid.png", nrow=n_classes, padding=2)

    ckpt_path = os.path.join(args.checkpoint_dir, f"ddpm_{args.dataset}.pt")
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path} and sample preview to assets/generated_grid.png")


if __name__ == "__main__":
    main()
