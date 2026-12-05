import torch
import torch.nn.functional as F


class GaussianDiffusion:
    """Linear-schedule DDPM forward noising and Classifier-Free Guidance (CFG) reverse sampler."""

    def __init__(
        self,
        T: int = 150,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        n_classes: int = 10,
        device: torch.device = torch.device("cpu"),
    ):
        self.T = T
        self.n_classes = n_classes
        self.device = device

        self.beta = torch.linspace(beta_start, beta_end, T, device=device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)
        self.sqrt_alpha_inv = torch.sqrt(1.0 / self.alpha)
        self.pred_noise_coeff = (1.0 - self.alpha) / self.sqrt_one_minus_alpha_bar

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion process: adds Gaussian noise at timestep t."""
        t_idx = t.long()
        noise = torch.randn_like(x_0)
        sqrt_ab = self.sqrt_alpha_bar[t_idx, None, None, None]
        sqrt_omab = self.sqrt_one_minus_alpha_bar[t_idx, None, None, None]
        x_t = sqrt_ab * x_0 + sqrt_omab * noise
        return x_t, noise

    def get_context_mask(
        self, labels: torch.Tensor, drop_prob: float = 0.1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One-hot encodes class labels and applies Bernoulli dropout for CFG training."""
        c_hot = F.one_hot(labels.long(), num_classes=self.n_classes).float().to(self.device)
        c_mask = torch.bernoulli(torch.ones_like(c_hot) * (1.0 - drop_prob)).to(self.device)
        return c_hot, c_mask

    def compute_loss(
        self, model: torch.nn.Module, x_0: torch.Tensor, labels: torch.Tensor, drop_prob: float = 0.1
    ) -> torch.Tensor:
        batch_size = x_0.shape[0]
        t = torch.randint(0, self.T, (batch_size,), device=self.device)
        x_noisy, noise = self.q_sample(x_0, t)
        c_hot, c_mask = self.get_context_mask(labels, drop_prob=drop_prob)
        noise_pred = model(x_noisy, t.float(), c_hot, c_mask)
        return F.mse_loss(noise, noise_pred)

    @torch.no_grad()
    def reverse_step(self, x_t: torch.Tensor, t_idx: int, predicted_noise: torch.Tensor) -> torch.Tensor:
        u_t = self.sqrt_alpha_inv[t_idx] * (x_t - self.pred_noise_coeff[t_idx] * predicted_noise)
        if t_idx == 0:
            return u_t
        sigma_t = torch.sqrt(self.beta[t_idx - 1])
        return u_t + sigma_t * torch.randn_like(x_t)

    @torch.no_grad()
    def sample_cfg(
        self,
        model: torch.nn.Module,
        labels: torch.Tensor,
        guidance_weight: float = 2.0,
        img_ch: int = 1,
        img_size: int = 28,
        capture_steps: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Generates class-conditioned images using Classifier-Free Diffusion Guidance."""
        model.eval()
        n_samples = len(labels)
        x_t = torch.randn((n_samples, img_ch, img_size, img_size), device=self.device)

        c_hot = F.one_hot(labels.long().to(self.device), num_classes=self.n_classes).float()
        c_double = c_hot.repeat(2, 1)
        c_mask = torch.ones_like(c_double)
        c_mask[n_samples:] = 0.0

        snapshots = []
        stride = max(1, self.T // capture_steps) if capture_steps > 0 else 0

        for step in reversed(range(self.T)):
            t_batch = torch.full((2 * n_samples,), step, device=self.device, dtype=torch.float32)
            x_double = x_t.repeat(2, 1, 1, 1)

            eps = model(x_double, t_batch, c_double, c_mask)
            eps_cond = eps[:n_samples]
            eps_uncond = eps[n_samples:]
            eps_guided = eps_uncond + guidance_weight * (eps_cond - eps_uncond)

            x_t = self.reverse_step(x_t, step, eps_guided)
            if stride > 0 and (step % stride == 0 or step == 0):
                snapshots.append(x_t.detach().cpu().clamp(0.0, 1.0))

        return x_t.detach().cpu().clamp(0.0, 1.0), snapshots
