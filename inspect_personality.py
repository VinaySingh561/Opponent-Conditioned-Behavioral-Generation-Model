import torch, json, numpy as np, matplotlib.pyplot as plt
from src.personality_model import PersonalityVAE
from src.personality_dataset import PersonalityDataset

PLAYER = "Carlsen,Magnus"   # change to any name in players.json

ds = PersonalityDataset()
model = PersonalityVAE()
model.load_state_dict(torch.load("data/personality_model.pt",map_location="cpu"))
model.eval()

actual = []
pred = []
opponents = []

with torch.no_grad():
    for idx,k in enumerate(ds.keys):
        p1,p2 = k.split("__")
        if p1 != PLAYER:
            continue
        xi,xj,dx = ds[idx]
        out,_ = model(xi.unsqueeze(0),xj.unsqueeze(0),dx.unsqueeze(0))
        actual.append(dx.numpy())
        pred.append(out.squeeze().numpy())
        opponents.append(p2)

actual = np.array(actual)
pred = np.array(pred)

# -----------------------------
# Overall personality drift
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(actual.mean(0),label="Actual")
plt.plot(pred.mean(0),label="Predicted")
plt.legend(); plt.title(f"{PLAYER} Mean Personality Shift")
plt.show()

# -----------------------------
# Interaction scatter plot
# -----------------------------
plt.figure(figsize=(6,6))
plt.scatter(actual[:,0], pred[:,0])
plt.xlabel("Actual Fork Drift")
plt.ylabel("Predicted Fork Drift")
plt.title(f"{PLAYER}: Tactical Aggression Interaction")
plt.show()

# -----------------------------
# Opponent-specific effect
# -----------------------------
for i,opp in enumerate(opponents[:5]):
    plt.figure(figsize=(8,4))
    plt.plot(actual[i],label="Actual")
    plt.plot(pred[i],label="Predicted")
    plt.legend(); plt.title(f"{PLAYER} vs {opp}")
    plt.show()
