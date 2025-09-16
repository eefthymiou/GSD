import math
from typing import List, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F

class BetaVAE(nn.Module):
    """
    VAE for plane features [B, C=in_channels, 64, 64].
    Encoder: Conv downsamples 64->2; heads output μ and log σ² (log-variance).
    Decoder: MLP -> ConvTranspose up to [B, C, 64, 64].

    Loss: recon (SmoothL1 or Charbonnier) + β * KL(q||N(0, kl_std^2 I)) with free-bits.
    """

    num_iter = 0  # global static counter (if you want capacity annealing elsewhere)

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        hidden_dims: List[int] = None,
        *,
        kl_std: float = 1.0,
        dropout: float = 0.2,
        # legacy / unused in this cleaned version, kept for BC:
        beta: float = 4.0,
        gamma: float = 10.0,
        max_capacity: float = 25.0,
        Capacity_max_iter: float = 1e5,
        loss_type: str = "B",
        use_charbonnier: bool = False,
        free_nats: float = 0.1,
        recon_type: str = "l1+mse",        # {"l1","mse","l1+mse"}
        l1_l2_alpha: float = 0.8          # for "l1+mse": total = α*L1 + (1-α)*MSE
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.kl_std = kl_std
        self.use_charbonnier = use_charbonnier
        self.free_nats = free_nats
        self.recon_type = recon_type.lower()
        self.l1_l2_alpha = float(l1_l2_alpha)

        # keep legacy attributes (unused in core loss) for compatibility
        self.beta = beta
        self.gamma = gamma
        self.loss_type = loss_type
        self.C_max = torch.tensor([max_capacity], dtype=torch.float32)
        self.C_stop_iter = Capacity_max_iter

        if hidden_dims is None:
            hidden_dims = [512, 512, 512, 512, 512]
        enc_hidden_dims = list(hidden_dims)           # encoder channels
        dec_hidden_dims = list(reversed(hidden_dims)) # decoder channels
        dropout_p = float(dropout)

        # ---- Encoder ----
        enc_blocks: List[nn.Module] = []
        in_ch = in_channels
        for h in enc_hidden_dims:
            enc_blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, h, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout2d(p=dropout_p),
                )
            )
            in_ch = h
        self.encoder = nn.Sequential(*enc_blocks)

        # After 5 downsamples: 64 -> 2 -> flatten to h*2*2 = 4h
        flat_dim = enc_hidden_dims[-1] * 4
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_var = nn.Linear(flat_dim, latent_dim)

        # ---- Decoder ----
        self.decoder_input = nn.Linear(latent_dim, dec_hidden_dims[0] * 4)

        dec_blocks: List[nn.Module] = []
        for i in range(len(dec_hidden_dims) - 1):
            dec_blocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        dec_hidden_dims[i],
                        dec_hidden_dims[i + 1],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                    ),
                    nn.BatchNorm2d(dec_hidden_dims[i + 1]),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout2d(p=dropout_p),
                )
            )
        self.decoder = nn.Sequential(*dec_blocks)

        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                dec_hidden_dims[-1],
                dec_hidden_dims[-1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.BatchNorm2d(dec_hidden_dims[-1]),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(dec_hidden_dims[-1], out_channels=in_channels, kernel_size=3, padding=1),
            # nn.Tanh()  # optional if your targets are scaled to [-1,1]
        )

    # --------- Core VAE ops ---------

    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        x: [B, C, 64, 64] -> returns (mu, log_var) both [B, D]
        """
        h = self.encoder(x)                 # [B, H, 2, 2]
        h = torch.flatten(h, start_dim=1)   # [B, H*4]
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var

    def reparameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:
        """
        z = mu + sigma * eps, eps ~ N(0, I)
        """
        log_var = torch.clamp(log_var, min=-10.0, max=10.0)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: Tensor) -> Tensor:
        """
        z: [B, D] -> recon: [B, C, 64, 64]
        """
        h = self.decoder_input(z)                 # [B, H*4]
        h = h.view(-1, int(h.shape[-1] // 4), 2, 2)
        h = self.decoder(h)
        x_hat = self.final_layer(h)
        return x_hat

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Returns (recons, data, mu, log_var, z)
        """
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recons = self.decode(z)
        return recons, x, mu, log_var, z

    # --------- Loss helpers ---------
    @staticmethod
    def _l1(x_hat: Tensor, x: Tensor) -> Tensor:
        return F.l1_loss(x_hat, x, reduction="mean")
    
    @staticmethod
    def _mse(x_hat: Tensor, x: Tensor) -> Tensor:
        return F.mse_loss(x_hat, x, reduction="mean")
    
    @staticmethod
    def _smooth_l1(x_hat: Tensor, x: Tensor, beta: float = 1.0) -> Tensor:
        """
        SmoothL1 (Huber) loss.
        Quadratic when |e| < beta, linear otherwise.
        """
        return F.smooth_l1_loss(x_hat, x, beta=beta, reduction="mean")
    
    def _recon_loss(self, x_hat: Tensor, x: Tensor) -> Tensor:
        """
        Supports:
          - 'l1'        : |e|
          - 'mse'       : e^2
          - 'l1+mse'    : α*L1 + (1-α)*MSE
          - 'smoothl1'  : Smooth L1 (Huber)
        """
        rt = self.recon_type
    
        if rt == "l1":
            return self._l1(x_hat, x)
    
        elif rt == "mse":
            return self._mse(x_hat, x)
    
        elif rt == "l1+mse":
            a = min(max(self.l1_l2_alpha, 0.0), 1.0)
            return a * self._l1(x_hat, x) + (1.0 - a) * self._mse(x_hat, x)
    
        elif rt == "smoothl1":
            return self._smooth_l1(x_hat, x, beta=1.0)
    
        else:
            raise ValueError(f"Unknown recon_type: {rt}")
                
    @staticmethod
    def _kl_normal_isotropic(
        mu: Tensor,
        log_var: Tensor,
        kl_std: float = 1.0,
        free_nats: float = 0.1,
    ) -> Tensor:
        """
        KL( N(mu, diag(exp(log_var))) || N(0, kl_std^2 I) ), mean over batch & dims.
        Applies free-bits (floor per-dim) to avoid collapse.
        """
        log_var = torch.clamp(log_var, min=-10.0, max=10.0)
        var = torch.exp(log_var)                # σ^2
        s02 = float(kl_std) ** 2                # prior variance

        # per-dim KL: 0.5 * (var/s02 + mu^2/s02 - 1 - log(var/s02))
        kl_per_dim = 0.5 * (var / s02 + (mu ** 2) / s02 - 1.0 - (log_var - math.log(s02)))

        if free_nats is not None and free_nats > 0:
            kl_per_dim = torch.clamp(kl_per_dim, min=free_nats)

        return kl_per_dim.mean()

    def loss_function(self, *args, **kwargs):
        """
        Expects args = (recons, data, mu, log_var, ...)
        And kwargs contains M_N (annealed β / KL weight).
        Returns: total, recon, kl, kl_weighted
        """
        recons, data, mu, log_var = args[0], args[1], args[2], args[3]
        kld_weight = float(kwargs.get("M_N", 1.0))

        # recon
        recon_loss = self._recon_loss(recons, data)

        # KL
        kl_loss = self._kl_normal_isotropic(
            mu, log_var, kl_std=self.kl_std, free_nats=self.free_nats
        )

        kl_weighted = kld_weight * kl_loss
        total = recon_loss + kl_weighted
        return total, recon_loss, kl_loss, kl_weighted

    # --------- Utilities ---------

    def sample(self, num_samples: int) -> Tensor:
        """
        Sample z ~ N(0, I) and decode.
        """
        device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)

    def generate(self, x: Tensor) -> Tensor:
        """Return reconstruction for given input batch."""
        return self.forward(x)[0]

    def get_mu(self, x: Tensor) -> Tensor:
        """Deterministic embedding μ for batch x."""
        mu, _ = self.encode(x)
        return mu

    def get_z(self, x: Tensor) -> Tensor:
        """Stochastic latent sample z for batch x."""
        mu, log_var = self.encode(x)
        return self.reparameterize(mu, log_var)