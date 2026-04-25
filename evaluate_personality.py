import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.personality_model import PersonalityVAE
from src.personality_dataset import PersonalityDataset

OUT_DIR = Path("evaluation_results")
OUT_DIR.mkdir(exist_ok=True)

# -----------------------
# Load model & dataset
# -----------------------
ds = PersonalityDataset()
model = PersonalityVAE()
model.load_state_dict(torch.load("data/personality_model.pt", map_location="cpu"))
model.eval()

sign_matches = []
pearson_corrs = []

all_actual = []
all_pred = []

# -----------------------
# Metric computation
# -----------------------
with torch.no_grad():
    for i in range(len(ds)):
        xi, xj, dx = ds[i]
        out, _ = model(xi.unsqueeze(0), xj.unsqueeze(0), dx.unsqueeze(0))

        pred = out.squeeze().numpy()
        gt = dx.numpy()

        sign_matches.append((np.sign(pred) == np.sign(gt)).mean())

        if np.std(pred) > 0 and np.std(gt) > 0:
            pearson_corrs.append(np.corrcoef(pred, gt)[0,1])

        all_actual.append(gt)
        all_pred.append(pred)

sign_acc = float(np.mean(sign_matches))
pearson_mean = float(np.nanmean(pearson_corrs))

metrics = {
    "directional_accuracy": sign_acc,
    "mean_pearson_correlation": pearson_mean,
    "num_samples": len(ds)
}

json.dump(metrics, open(OUT_DIR/"metrics.json","w"), indent=2)
print(metrics)

# -----------------------
# Global distribution plot
# -----------------------
plt.figure()
plt.hist(np.array(sign_matches), bins=20)
plt.title("Directional Accuracy Distribution")
plt.xlabel("Sign Match Ratio")
plt.ylabel("Count")
plt.savefig(OUT_DIR/"directional_accuracy_distribution.png")
plt.close()

# -----------------------
# Feature-wise average drift
# -----------------------
mean_actual = np.mean(all_actual, axis=0)
mean_pred = np.mean(all_pred, axis=0)

plt.figure(figsize=(10,5))
plt.plot(mean_actual, label="Actual Δ")
plt.plot(mean_pred, label="Predicted Δ")
plt.legend()
plt.title("Mean Personality Drift: Actual vs Predicted")
plt.savefig(OUT_DIR/"mean_drift_comparison.png")
plt.close()

# -----------------------
# Player-specific trajectories
# -----------------------
player_map = ds.keys
player_curves = {}

for idx,k in enumerate(player_map):
    p1,_ = k.split("__")
    player_curves.setdefault(p1, []).append((all_actual[idx], all_pred[idx]))

for player,vals in list(player_curves.items())[:10]:
    a = np.mean([v[0] for v in vals], axis=0)
    p = np.mean([v[1] for v in vals], axis=0)

    plt.figure(figsize=(10,5))
    plt.plot(a,label="Actual")
    plt.plot(p,label="Predicted")
    plt.legend()
    plt.title(f"{player} Personality Drift")
    plt.savefig(OUT_DIR/f"{player}_trajectory.png")
    plt.close()

print("All evaluation results saved to:", OUT_DIR)
