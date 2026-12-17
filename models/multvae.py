from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from typing_extensions import Self

from ..data.split import _binary_csr
from .base import FloatArray


class _SparseRows(Dataset[Tensor]):
    def __init__(self, matrix: sp.csr_matrix) -> None:
        self.matrix = matrix

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    def __getitem__(self, index: int) -> Tensor:
        return torch.from_numpy(self.matrix[index].toarray().ravel().astype(np.float32))


class _MultVAENetwork(nn.Module):
    def __init__(self, n_items: int, hidden_dim: int, latent_dim: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Sequential(nn.Linear(n_items, hidden_dim), nn.Tanh())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_variance = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, n_items)

    def forward(self, values: Tensor, *, sample: bool) -> tuple[Tensor, Tensor, Tensor]:
        normalized = nn.functional.normalize(values, p=2, dim=1)
        hidden = self.encoder(self.dropout(normalized))
        mean = self.mu(hidden)
        log_variance = self.log_variance(hidden).clamp(-10.0, 10.0)
        if sample:
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        else:
            latent = mean
        return self.decoder(latent), mean, log_variance


class MultVAE:
    """Mult-VAE baseline with multinomial likelihood and KL annealing."""

    def __init__(
        self,
        hidden_dim: int = 200,
        latent_dim: int = 64,
        dropout: float = 0.5,
        epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        anneal_steps: int = 20_000,
        max_kl_weight: float = 0.2,
        device: str | None = None,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.anneal_steps = anneal_steps
        self.max_kl_weight = max_kl_weight
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        self.network_: _MultVAENetwork | None = None
        self.loss_history_: list[float] = []

    def fit(self, interactions: sp.csr_matrix) -> Self:
        matrix = _binary_csr(interactions)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        network = _MultVAENetwork(matrix.shape[1], self.hidden_dim, self.latent_dim, self.dropout).to(
            self.device
        )
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            _SparseRows(matrix), batch_size=self.batch_size, shuffle=True, generator=generator
        )
        updates = 0
        self.loss_history_ = []
        for _ in range(self.epochs):
            network.train()
            total_loss = 0.0
            examples = 0
            for batch in loader:
                values = batch.to(self.device, non_blocking=True)
                logits, mean, log_variance = network(values, sample=True)
                negative_log_likelihood = (
                    -(nn.functional.log_softmax(logits, dim=1) * values).sum(dim=1).mean()
                )
                kl = -0.5 * torch.sum(1.0 + log_variance - mean.square() - log_variance.exp(), dim=1).mean()
                anneal = min(self.max_kl_weight, updates / max(1, self.anneal_steps))
                loss = negative_log_likelihood + anneal * kl
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * values.shape[0]
                examples += values.shape[0]
                updates += 1
            self.loss_history_.append(total_loss / max(1, examples))
        self.network_ = network
        return self

    def score(self, users: npt.NDArray[np.int64], interactions: sp.csr_matrix) -> FloatArray:
        if self.network_ is None:
            raise RuntimeError("fit must be called before score")
        values = torch.from_numpy(interactions[users].toarray().astype(np.float32, copy=False)).to(
            self.device
        )
        self.network_.eval()
        with torch.inference_mode():
            logits, _, _ = self.network_(values, sample=False)
        result = cast(npt.NDArray[np.float32], logits.cpu().numpy())
        return result.astype(np.float32, copy=False)
