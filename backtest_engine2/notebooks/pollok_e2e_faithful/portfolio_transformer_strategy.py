"""Pollok Portfolio Transformer policy (a-2607-00475) — in-notebook torch model.

hyperparam_source=assumed for all numeric architecture/optim values (paper names
AdamW/OneCycleLR/GELU/pre-LN/grad-clip qualitatively only).

Tokenization note: causal MHA runs over the lookback time axis (length L).
Cross-section enters as the feature vector of N daily returns at each t
(Linear N→d_model), so attention is over time with asset mixing in the
embedding — tractable vs flattening L×N tokens. Still 4 enc + 4 dec, Time2Vec,
GRN, causal mask, signed-softmax.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from backtest.risk import RiskConfig
from backtest.strategy import Strategy

ASSUMED = dict(
    lookback=60,
    d_model=64,
    n_heads=4,
    n_enc=4,
    n_dec=4,
    d_hidden=128,
    dropout=0.10,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=64,
    epochs_smoke=8,
    onecycle_pct_start=0.30,
    grad_clip=1.0,
    seed=0,
    n_seeds=1,
    tokenization="time_axis_L_with_asset_feature_mix",
)


def signed_softmax(scores: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """w_i = sign(s_i) * exp(|s_i|) / sum_j exp(|s_j|) over eligible j."""
    abs_s = scores.abs()
    if mask is not None:
        abs_s = abs_s.masked_fill(~mask, -1e9)
    w = torch.sign(scores) * torch.softmax(abs_s, dim=-1)
    if mask is not None:
        w = w * mask.float()
        denom = w.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w = w / denom
    return w


class Time2Vec(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim < 2:
            raise ValueError("Time2Vec dim must be >= 2")
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(dim - 1))
        self.b = nn.Parameter(torch.zeros(dim - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        linear = self.w0 * t + self.b0
        periodic = torch.sin(t * self.w + self.b)
        return torch.cat([linear, periodic], dim=-1)


class GRN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.gate = nn.Linear(d_hidden, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        out = self.fc2(h) * torch.sigmoid(self.gate(h))
        return self.norm(x + self.drop(out))


class EncBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.grn = GRN(d_model, d_hidden, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(x)
        out, _ = self.attn(q, q, q, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(out)
        return self.grn(x)


class DecBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_mem = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.grn = GRN(d_model, d_hidden, dropout)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, self_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        q = self.norm_q(x)
        out, _ = self.self_attn(q, q, q, attn_mask=self_mask, need_weights=False)
        x = x + self.drop(out)
        q2 = self.norm_q(x)
        mem = self.norm_mem(memory)
        out2, _ = self.cross_attn(q2, mem, mem, need_weights=False)
        x = x + self.drop(out2)
        return self.grn(x)


class PortfolioTransformerNet(nn.Module):
    """4-encoder / 4-decoder + Time2Vec + GRN + causal time mask → N scores."""

    def __init__(
        self,
        n_assets: int,
        lookback: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_enc: int = 4,
        n_dec: int = 4,
        d_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.lookback = lookback
        self.d_model = d_model
        self.in_proj = nn.Linear(n_assets, d_model)
        self.t2v = Time2Vec(d_model)
        self.enc = nn.ModuleList(
            [EncBlock(d_model, n_heads, d_hidden, dropout) for _ in range(n_enc)]
        )
        self.dec = nn.ModuleList(
            [DecBlock(d_model, n_heads, d_hidden, dropout) for _ in range(n_dec)]
        )
        self.out = nn.Linear(d_model, n_assets)

    def _causal_mask(self, L: int, device: torch.device) -> torch.Tensor:
        # float mask: -inf blocks future time steps
        m = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
        mask = torch.zeros(L, L, device=device)
        return mask.masked_fill(m, float("-inf"))

    def scores(self, rets: torch.Tensor) -> torch.Tensor:
        # rets (B, L, N) -> scores (B, N)
        B, L, N = rets.shape
        x = self.in_proj(rets)  # (B, L, d)
        t = torch.arange(L, device=rets.device, dtype=rets.dtype).view(1, L, 1) / max(L - 1, 1)
        x = x + self.t2v(t)
        mask = self._causal_mask(L, rets.device)
        h = x
        for layer in self.enc:
            h = layer(h, mask)
        # decoder query = last causal state (one token)
        q = h[:, -1:, :]
        for layer in self.dec:
            q = layer(q, h, self_mask=None)
        return self.out(q.squeeze(1))

    def forward(
        self, rets: torch.Tensor, eligible: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return signed_softmax(self.scores(rets), mask=eligible)


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class PollokPortfolioTransformerStrategy(Strategy):
    """Primary Pollok policy: Portfolio Transformer → signed-softmax unit-gross."""

    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=None, max_gross=1.0, max_net=1.0)

    def __init__(
        self,
        n_assets: int = 16,
        lookback: int = ASSUMED["lookback"],
        d_model: int = ASSUMED["d_model"],
        n_heads: int = ASSUMED["n_heads"],
        n_enc: int = ASSUMED["n_enc"],
        n_dec: int = ASSUMED["n_dec"],
        d_hidden: int = ASSUMED["d_hidden"],
        dropout: float = ASSUMED["dropout"],
        lr: float = ASSUMED["lr"],
        weight_decay: float = ASSUMED["weight_decay"],
        batch_size: int = ASSUMED["batch_size"],
        epochs: int = ASSUMED["epochs_smoke"],
        onecycle_pct_start: float = ASSUMED["onecycle_pct_start"],
        grad_clip: float = ASSUMED["grad_clip"],
        seed: int = ASSUMED["seed"],
        val_fraction: float = 0.10,
        early_stop_patience: int = 5,
        device: Optional[str] = None,
    ):
        self.n_assets = n_assets
        self.lookback = lookback
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_enc = n_enc
        self.n_dec = n_dec
        self.d_hidden = d_hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.onecycle_pct_start = onecycle_pct_start
        self.grad_clip = grad_clip
        self.seed = seed
        self.val_fraction = val_fraction
        self.early_stop_patience = early_stop_patience
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model: Optional[PortfolioTransformerNet] = None
        self.asset_order: Optional[list[str]] = None
        self.train_loss_history: list[float] = []
        self.val_loss_history: list[float] = []
        self.fitted = False

    def __repr__(self) -> str:
        return (
            f"PollokPortfolioTransformerStrategy("
            f"lookback={self.lookback},d_model={self.d_model},n_enc={self.n_enc},"
            f"n_dec={self.n_dec},epochs={self.epochs},seed={self.seed})"
        )

    def required_data(self) -> dict:
        return {"prices": None}

    def _build_model(self) -> PortfolioTransformerNet:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        net = PortfolioTransformerNet(
            n_assets=self.n_assets,
            lookback=self.lookback,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_enc=self.n_enc,
            n_dec=self.n_dec,
            d_hidden=self.d_hidden,
            dropout=self.dropout,
        )
        net.apply(_init_weights)
        return net.to(self.device)

    def _returns_matrix(self, prices: pd.DataFrame) -> pd.DataFrame:
        return prices.pct_change(fill_method=None)

    def fit(self, data) -> None:
        prices = data.prices.copy()
        self.asset_order = list(prices.columns)
        self.n_assets = len(self.asset_order)
        rets = self._returns_matrix(prices).iloc[1:]
        L = self.lookback
        if len(rets) < L + 2:
            raise ValueError(f"fit needs >{L+2} return rows; got {len(rets)}")

        R = rets.to_numpy(dtype=np.float64)
        ends = np.arange(L - 1, len(R) - 1)
        X_list, y_list, m_list = [], [], []
        for t in ends:
            window = R[t - L + 1 : t + 1]
            nxt = R[t + 1]
            elig = np.isfinite(window[-1]) & np.isfinite(nxt)
            X_list.append(np.nan_to_num(window, nan=0.0))
            y_list.append(np.nan_to_num(nxt, nan=0.0))
            m_list.append(elig)

        X = torch.tensor(np.stack(X_list), dtype=torch.float32, device=self.device)
        Y = torch.tensor(np.stack(y_list), dtype=torch.float32, device=self.device)
        M = torch.tensor(np.stack(m_list), dtype=torch.bool, device=self.device)

        # Chronological 90/10 train/val (paper); no shuffle across the split.
        n_all = len(X)
        n_val = max(1, int(round(n_all * self.val_fraction))) if self.val_fraction > 0 else 0
        n_tr = n_all - n_val
        if n_tr < self.batch_size:
            n_val = 0
            n_tr = n_all
        Xtr, Ytr, Mtr = X[:n_tr], Y[:n_tr], M[:n_tr]
        Xva, Yva, Mva = (X[n_tr:], Y[n_tr:], M[n_tr:]) if n_val else (None, None, None)

        self.model = self._build_model()
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        steps_per = max(1, int(np.ceil(n_tr / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=self.lr,
            epochs=self.epochs,
            steps_per_epoch=steps_per,
            pct_start=self.onecycle_pct_start,
        )

        self.train_loss_history = []
        self.val_loss_history = []
        best_state = None
        best_val = float("inf")
        stale = 0

        def _batch_loss(xb, yb, mb) -> torch.Tensor:
            w = self.model(xb, eligible=mb)
            rp = (w * yb).sum(dim=-1)
            mu = rp.mean()
            sd = rp.std(unbiased=False).clamp_min(1e-6)
            return -(mu / sd)

        for ep in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n_tr, device=self.device)
            ep_losses = []
            for s in range(0, n_tr, self.batch_size):
                idx = perm[s : s + self.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = _batch_loss(Xtr[idx], Ytr[idx], Mtr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                opt.step()
                sched.step()
                ep_losses.append(float(loss.detach().cpu()))
            tr_loss = float(np.mean(ep_losses))
            self.train_loss_history.append(tr_loss)

            if Xva is not None and len(Xva) > 0:
                self.model.eval()
                with torch.no_grad():
                    v_loss = float(_batch_loss(Xva, Yva, Mva).cpu())
                self.val_loss_history.append(v_loss)
                improved = v_loss < best_val - 1e-6
                if improved:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                print(
                    f"  epoch {ep+1}/{self.epochs} train_loss={tr_loss:.4f} val_loss={v_loss:.4f}",
                    flush=True,
                )
                if stale >= self.early_stop_patience:
                    print(f"  early stop at epoch {ep+1} (patience={self.early_stop_patience})", flush=True)
                    break
            else:
                print(f"  epoch {ep+1}/{self.epochs} loss={tr_loss:.4f}", flush=True)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.to(self.device)
        self.model.eval()
        self.fitted = True

    def generate_weights(self, data, t) -> pd.Series:
        assets = list(data.assets)
        if not self.fitted or self.model is None or self.asset_order is None:
            return pd.Series(0.0, index=assets)
        prices = data.prices.reindex(columns=self.asset_order)
        rets = self._returns_matrix(prices).iloc[1:]
        if len(rets) < self.lookback:
            return pd.Series(0.0, index=assets)
        window = rets.iloc[-self.lookback :]
        last = window.iloc[-1]
        elig_full = last.notna().to_numpy()
        x = torch.tensor(
            np.nan_to_num(window.to_numpy(dtype=np.float64), nan=0.0)[None, ...],
            dtype=torch.float32,
            device=self.device,
        )
        m = torch.tensor(elig_full[None, :], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            w = self.model(x, eligible=m).cpu().numpy().reshape(-1)
        ser = pd.Series(w, index=self.asset_order)
        out = ser.reindex(assets).fillna(0.0)
        s = out.abs().sum()
        if s > 0:
            out = out / s
        return out
