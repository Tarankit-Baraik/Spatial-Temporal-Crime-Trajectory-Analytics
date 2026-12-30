"""Sequence model: a GRU reads the last 28 published days of an area and outputs a
negative binomial distribution for the target day's crime count.

It predicts a correction to the 28-day mean, so an untrained network already
equals the simple baseline. Training-only statistics scale every input.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import CFG, FEATURE_GROUPS

P = CFG["models"]["gru"]
CONTEXT = FEATURE_GROUPS["calendar"] + FEATURE_GROUPS["weather"] + ["rel_roll_7", "rel_roll_28", "rel_roll_90",
                                                                    "trend_7_28", "trend_28_90", "city_trend_7_90"]


class Net(nn.Module):
    def __init__(self, n_areas: int, n_context: int):
        super().__init__()
        self.gru = nn.GRU(4, P["hidden"], batch_first=True)
        self.area = nn.Embedding(n_areas, P["area_dim"])
        self.head = nn.Sequential(nn.Linear(P["hidden"] + P["area_dim"] + n_context, P["hidden"]), nn.ReLU(),
                                  nn.Dropout(P["dropout"]), nn.Linear(P["hidden"], 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, seq, area, context, log_base):
        _, h = self.gru(seq)
        out = self.head(torch.cat([h[-1], self.area(area), context], dim=1))
        return (log_base + out[:, 0]).exp(), (out[:, 1] - 2).exp()    # mean, dispersion


def _nb_nll(y, mu, alpha):
    r = 1 / alpha
    return -(torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
             + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu))).mean()


class GRUModel:
    def __init__(self, horizon: int):
        self.horizon = horizon

    def _inputs(self, x: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        t = self.dates.get_indexer(x["date"] - pd.Timedelta(days=self.horizon))
        steps = t[:, None] - np.arange(P["seq_len"] - 1, -1, -1)
        if steps.min() < 0:
            raise ValueError("Sequence reaches before the first observed day.")
        area = self.areas.get_indexer(x["community_area"])
        context = (x[CONTEXT].to_numpy(float) - self.mean) / self.std
        return (torch.as_tensor(self.steps[steps, area[:, None]], dtype=torch.float32), torch.as_tensor(area),
                torch.as_tensor(context, dtype=torch.float32),
                torch.as_tensor(np.log(x["roll_28"].to_numpy() + 0.5), dtype=torch.float32))

    def fit(self, train: pd.DataFrame, counts: pd.DataFrame, threshold: pd.Series) -> "GRUModel":
        """`counts` is the date x area matrix. Only days <= target date - horizon are read."""
        torch.manual_seed(CFG["seed"])
        # One thread on purpose. LightGBM, XGBoost and scikit-learn load a second OpenMP runtime into this
        # process, and on Windows torch's thread team once deadlocked in backward() next to it.
        torch.set_num_threads(1)
        self.dates, self.areas = counts.index, counts.columns
        level = np.log1p(counts.loc[:train["date"].max()].mean())
        dow = 2 * np.pi * counts.index.dayofweek.to_numpy()[:, None] / 7 * np.ones((1, counts.shape[1]))
        self.steps = np.stack([np.log1p(counts) - level, (counts - threshold) / np.sqrt(threshold + 1),
                               np.sin(dow), np.cos(dow)], axis=2)
        self.mean, std = train[CONTEXT].mean().to_numpy(), train[CONTEXT].std().to_numpy()
        self.std = np.where(std > 0, std, 1.0)
        inputs, y = self._inputs(train), torch.tensor(train["crime_count"].to_numpy(copy=True), dtype=torch.float32)
        self.net = Net(len(self.areas), len(CONTEXT))
        opt = torch.optim.AdamW(self.net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
        n_batches = -(-len(y) // P["batch_size"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, P["lr"] * 2, total_steps=P["epochs"] * n_batches)
        self.net.train()
        for _ in range(P["epochs"]):
            for i in torch.randperm(len(y)).split(P["batch_size"]):
                loss = _nb_nll(y[i], *self.net(*(v[i] for v in inputs)))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                schedule.step()
        if not torch.isfinite(loss):
            raise RuntimeError("GRU training diverged.")
        return self

    @torch.no_grad()
    def predict(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        inputs = self._inputs(x)
        parts = [self.net(*(v[i] for v in inputs)) for i in torch.arange(len(x)).split(8192)]
        return tuple(torch.cat([p[k] for p in parts]).numpy().astype(float) for k in (0, 1))
