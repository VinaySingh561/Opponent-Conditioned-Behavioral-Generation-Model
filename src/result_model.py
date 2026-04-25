import torch
import torch.nn as nn

class WinPredictor(nn.Module):
    def __init__(self, dim=20, d_model=64, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()

        self.input_proj = nn.Linear(dim, d_model)
        self.norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model*3 + 1, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, Sa, Sb, D, elo):
        x = torch.stack([Sa, Sb, D], dim=1)
        x = self.norm(self.input_proj(x))
        h = self.encoder(x).reshape(x.size(0), -1)
        return self.head(torch.cat([h, elo], dim=1)).squeeze(1)
