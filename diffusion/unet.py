import math
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange


class GELUConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, group_size: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(group_size, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class RearrangePoolBlock(nn.Module):
    def __init__(self, in_chs: int, group_size: int):
        super().__init__()
        self.rearrange = Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1=2, p2=2)
        self.conv = GELUConvBlock(4 * in_chs, in_chs, group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.rearrange(x))


class ResidualConvBlock(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, group_size: int):
        super().__init__()
        self.conv1 = GELUConvBlock(in_chs, out_chs, group_size)
        self.conv2 = GELUConvBlock(out_chs, out_chs, group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        return x1 + self.conv2(x1)


class DownBlock(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, group_size: int):
        super().__init__()
        self.model = nn.Sequential(
            GELUConvBlock(in_chs, out_chs, group_size),
            GELUConvBlock(out_chs, out_chs, group_size),
            RearrangePoolBlock(out_chs, group_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class UpBlock(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, group_size: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(2 * in_chs, out_chs, kernel_size=2, stride=2),
            GELUConvBlock(out_chs, out_chs, group_size),
            GELUConvBlock(out_chs, out_chs, group_size),
            GELUConvBlock(out_chs, out_chs, group_size),
            GELUConvBlock(out_chs, out_chs, group_size),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = torch.cat((x, skip), dim=1)
        return self.model(x)


class SinusoidalPositionEmbedBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)
        args = time[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class EmbedBlock(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.model = nn.Sequential(
            nn.Linear(input_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
            nn.Unflatten(1, (emb_dim, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.view(-1, self.input_dim))


class ConditionalUNet(nn.Module):
    """Conditional U-Net for DDPM noise prediction with timestep and class embeddings."""

    def __init__(
        self,
        T: int = 150,
        img_ch: int = 1,
        img_size: int = 28,
        down_chs: tuple = (64, 64, 128),
        t_embed_dim: int = 8,
        c_embed_dim: int = 10,
    ):
        super().__init__()
        self.T = T
        up_chs = down_chs[::-1]
        latent_size = img_size // (2 ** (len(down_chs) - 1))
        small_group = 8
        big_group = 32

        self.down0 = ResidualConvBlock(img_ch, down_chs[0], small_group)
        self.down1 = DownBlock(down_chs[0], down_chs[1], big_group)
        self.down2 = DownBlock(down_chs[1], down_chs[2], big_group)
        self.to_vec = nn.Sequential(nn.Flatten(), nn.GELU())

        flat_dim = down_chs[2] * (latent_size ** 2)
        self.dense_emb = nn.Sequential(
            nn.Linear(flat_dim, down_chs[1]),
            nn.ReLU(),
            nn.Linear(down_chs[1], down_chs[1]),
            nn.ReLU(),
            nn.Linear(down_chs[1], flat_dim),
            nn.ReLU(),
        )

        self.sinusoidal_time = SinusoidalPositionEmbedBlock(t_embed_dim)
        self.t_emb1 = EmbedBlock(t_embed_dim, up_chs[0])
        self.t_emb2 = EmbedBlock(t_embed_dim, up_chs[1])
        self.c_emb1 = EmbedBlock(c_embed_dim, up_chs[0])
        self.c_emb2 = EmbedBlock(c_embed_dim, up_chs[1])

        self.up0 = nn.Sequential(
            nn.Unflatten(1, (up_chs[0], latent_size, latent_size)),
            GELUConvBlock(up_chs[0], up_chs[0], big_group),
        )
        self.up1 = UpBlock(up_chs[0], up_chs[1], big_group)
        self.up2 = UpBlock(up_chs[1], up_chs[2], big_group)

        self.out = nn.Sequential(
            nn.Conv2d(2 * up_chs[-1], up_chs[-1], kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(small_group, up_chs[-1]),
            nn.ReLU(),
            nn.Conv2d(up_chs[-1], img_ch, kernel_size=3, stride=1, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> torch.Tensor:
        down0 = self.down0(x)
        down1 = self.down1(down0)
        down2 = self.down2(down1)

        latent = self.dense_emb(self.to_vec(down2))

        t_norm = t.view(-1).float() / self.T
        t_feat = self.sinusoidal_time(t_norm)
        t_emb1 = self.t_emb1(t_feat)
        t_emb2 = self.t_emb2(t_feat)

        c_masked = c * c_mask
        c_emb1 = self.c_emb1(c_masked)
        c_emb2 = self.c_emb2(c_masked)

        up0 = self.up0(latent)
        up1 = self.up1(c_emb1 * up0 + t_emb1, down2)
        up2 = self.up2(c_emb2 * up1 + t_emb2, down1)
        return self.out(torch.cat((up2, down0), dim=1))
