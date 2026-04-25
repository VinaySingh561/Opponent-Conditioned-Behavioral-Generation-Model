import json, torch, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.manifold import TSNE
from matplotlib.patches import FancyArrowPatch
from src_dynamic.personality_dynamics_model import PersonalityDynamics
from src.personality_dataset import FEATURE_KEYS

sns.set_theme(style="whitegrid", font_scale=1.2)

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
FAMOUS = [
    "Kasparov, Gary","Karpov, Anatoly","Carlsen,Magnus",
    "Anand, Viswanathan","Fischer,Robert","Nakamura, Hikaru"
]

STEPS = 8
MODEL_PATH = "data/personality_dynamics.pt"

# -------------------------------------------------
# LOAD
# -------------------------------------------------
players = json.load(open("data/players.json"))
inter = json.load(open("data/interactions.json"))

model = PersonalityDynamics()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

def vec_player(p):
    return np.mean([
        np.array([g.get(k,0) for k in FEATURE_KEYS], dtype=np.float32)
        for g in players[p]
    ], axis=0)

# -------------------------------------------------
# BUILD TRAJECTORIES
# -------------------------------------------------
trajectories = {}

for A in FAMOUS:
    for B in FAMOUS:
        if A != B:
            key = f"{A}__{B}"
            if key not in inter:
                continue

            zA = vec_player(A)
            zB = vec_player(B)
            D  = np.mean([x["delta_white"] for x in inter[key]], axis=0)

            traj = [zA]

            for _ in range(STEPS):
                with torch.no_grad():
                    zA = model(
                        torch.tensor(zA,dtype=torch.float32).unsqueeze(0),
                        torch.tensor(zB,dtype=torch.float32).unsqueeze(0),
                        torch.tensor(D ,dtype=torch.float32).unsqueeze(0),
                        torch.ones(1,1)
                    ).squeeze().numpy()
                traj.append(zA)

            trajectories[(A,B)] = np.array(traj)

# -------------------------------------------------
# MANIFOLD PROJECTION
# -------------------------------------------------
all_points = np.vstack([t for t in trajectories.values()])
Z = TSNE(2, perplexity=8, learning_rate=80, init="pca", random_state=0).fit_transform(all_points)

ptr = 0
for k in trajectories:
    n = len(trajectories[k])
    trajectories[k] = Z[ptr:ptr+n]
    ptr += n

# -------------------------------------------------
# PLOT
# -------------------------------------------------
plt.figure(figsize=(15,12))

palette = sns.color_palette("tab10", len(FAMOUS))

for idx,((A,B),traj) in enumerate(trajectories.items()):
    c = palette[FAMOUS.index(A)]
    for i in range(len(traj)-1):
        plt.arrow(
            traj[i,0], traj[i,1],
            traj[i+1,0]-traj[i,0],
            traj[i+1,1]-traj[i,1],
            color=c, alpha=0.3, head_width=0.8
        )

    plt.scatter(traj[0,0], traj[0,1], s=160, color=c, edgecolors="black")
    plt.text(traj[0,0], traj[0,1], A.split(",")[0], fontsize=11, weight="bold")

plt.title("Personality Evolution Manifold Under Opponent Interaction", fontsize=18, weight="bold")
plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.tight_layout()
plt.savefig("evaluation_results/personality_dynamics_manifold.pdf")
plt.show()
