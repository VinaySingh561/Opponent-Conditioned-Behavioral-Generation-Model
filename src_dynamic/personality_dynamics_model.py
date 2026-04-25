import torch
import torch.nn as nn

DIM = 20
LATENT = 16

# Combined token size = a + b + d + color = 20*3 + 1 = 61
TOKEN_DIM = DIM * 3 + 1

# Must be divisible by nhead = 4
D_MODEL = ((TOKEN_DIM + 3) // 4) * 4  # round up to nearest multiple of 4

class PersonalityDynamics(nn.Module):
    def __init__(self):
        super().__init__()

        self.input_proj = nn.Linear(TOKEN_DIM, D_MODEL)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=4,
            dim_feedforward=128,
            dropout=0.2,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.head = nn.Sequential(
            nn.Linear(D_MODEL, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, DIM)
        )

    def forward(self, a, b, d, color):
        """
        a, b, d : (B,20)
        color   : (B,1)
        """

        x = torch.cat([a, b, d, color], dim=1)   # (B,61)
        x = self.input_proj(x).unsqueeze(1)      # (B,1,D_MODEL)

        h = self.encoder(x).squeeze(1)           # (B,D_MODEL)

        return self.head(h)
