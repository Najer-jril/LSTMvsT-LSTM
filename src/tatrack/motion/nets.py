"""LSTM and T-LSTM encoder-decoder (Table 3.8, Eq. 3.3).

Encoder: 2 layers, hidden 64. Decoder: one LSTMCell + Linear, autoregressive over F
steps from the last observation, residual (next = previous + displacement). Decoder
state starts from (h, c) of the top encoder layer. No teacher forcing.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def decay(kind: str):
    if kind == "inv":
        return lambda k: 1.0 / (k + 1.0)
    if kind == "log":
        return lambda k: 1.0 / torch.log(math.e + k)
    raise ValueError(f"Unknown g '{kind}'")


class TLSTMLayer(nn.Module):
    """Time-aware LSTM layer (Baytas et al., 2017): short-term memory scaled by g(k)."""

    def __init__(self, input_size: int, hidden: int, g: str):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Linear(input_size + hidden, 4 * hidden)
        self.short = nn.Linear(hidden, hidden)        # W_d, b_d
        self.g = decay(g)

    def forward(self, x, k, valid):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden)
        c = x.new_zeros(B, self.hidden)
        outs = []
        for t in range(T):
            c_short = torch.tanh(self.short(c))
            c_adj = c - c_short + c_short * self.g(k[:, t]).unsqueeze(1)
            i, f, o, u = self.gates(torch.cat([x[:, t], h], dim=1)).chunk(4, dim=1)
            c_new = torch.sigmoid(f) * c_adj + torch.sigmoid(i) * torch.tanh(u)
            h_new = torch.sigmoid(o) * torch.tanh(c_new)
            m = valid[:, t].unsqueeze(1)
            h = torch.where(m, h_new, h)
            c = torch.where(m, c_new, c)
            outs.append(h)
        return torch.stack(outs, dim=1), h, c


class Decoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.cell = nn.LSTMCell(2, hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, last, h, c, steps: int):
        pos = last
        preds = []
        for _ in range(steps):
            h, c = self.cell(pos, (h, c))
            pos = pos + self.out(h)
            preds.append(pos)
        return torch.stack(preds, dim=1)


class MotionNet(nn.Module):
    def __init__(self, kind: str, hidden: int, layers: int, g: str | None = None):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.encoder = nn.LSTM(3, hidden, layers, batch_first=True)
        elif kind == "tlstm":
            self.layers = nn.ModuleList(
                [TLSTMLayer(2 if i == 0 else hidden, hidden, g) for i in range(layers)])
        else:
            raise ValueError(f"Unknown kind '{kind}'")
        self.decoder = Decoder(hidden)

    def encode(self, batch):
        if self.kind == "lstm":
            _, (h, c) = self.encoder(batch["lstm_x"])
            return h[-1], c[-1]
        x, k, valid = batch["t_x"], batch["t_k"], batch["t_valid"]
        for layer in self.layers:
            x, h, c = layer(x, k, valid)
        return h, c

    def forward(self, batch, steps: int):
        h, c = self.encode(batch)
        return self.decoder(batch["last"], h, c, steps)


def build_net(kind: str, cfg: dict, g: str | None = None) -> MotionNet:
    lc = cfg["lstm"]
    return MotionNet(kind, lc["hidden"], lc["encoder_layers"], g)


def to_tensors(enc: dict, device) -> dict[str, torch.Tensor]:
    keys = ("lstm_x", "t_x", "t_k", "t_valid", "last")
    return {k: torch.as_tensor(enc[k], device=device) for k in keys}
