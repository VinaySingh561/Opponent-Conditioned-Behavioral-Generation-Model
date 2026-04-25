import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from adjustText import adjust_text
from src.personality_dataset import FEATURE_KEYS

# ----------------------------------------------------
# CONFIG
# ----------------------------------------------------
FAMOUS_PLAYERS = [
    "Carlsen,Magnus","Kasparov, Gary","Abdusattorov,Nodirbek",
    "Anand, Viswanathan","Boleslavsky, Isaak","Caruana,Fabiano",
    "Gelfand,Boris","Grischuk,Alexander","Kramnik,Vladimir","Leko,Peter",
    "Ding,Liren","Erigaisi,Arjun","Gukesh D","Karpov, Anatoly",
    "Firouzja,Alireza","Fischer,Robert","Nakamura, Hikaru",
    "Nepomniachtchi,I","Nimzowitsch, Aaron","Karjakin, Sergei",
    "Topalov,Veselin","Tal, Mihail","Aronian, Levon","Reshevsky, Samuel",
    "Short, Nigel","Spassky,Boris","Steinitz, Wilhelm","Taimanov, Mark",
    "Botvinnik, Mikhail","Lasker, Emanuel","Capablanca, Jose",
    "Alekhine, Alexander"
]

sns.set_theme(style="whitegrid", font_scale=1.2)

# ----------------------------------------------------
# LOAD DATA
# ----------------------------------------------------
players = json.load(open("data/players.json"))

def vec(p):
    return np.mean([
        np.array([g.get(k,0) for k in FEATURE_KEYS], dtype=np.float32)
        for g in players[p]
    ], axis=0)

X, names = [], []
for p in FAMOUS_PLAYERS:
    if p in players:
        X.append(vec(p))
        names.append(p)

X = np.array(X)

# ----------------------------------------------------
# TSNE PROJECTION
# ----------------------------------------------------
Z = TSNE(
    n_components=2,
    perplexity=6,
    learning_rate=50,
    init="pca",
    random_state=42
).fit_transform(X)

# ----------------------------------------------------
# SIMILARITY GRAPH
# ----------------------------------------------------
D = pairwise_distances(Z)
K = 3
neighbors = np.argsort(D, axis=1)[:,1:K+1]

# ----------------------------------------------------
# PLOT
# ----------------------------------------------------
plt.figure(figsize=(15,11))
palette = sns.color_palette("husl", len(names))

# similarity edges
for i in range(len(Z)):
    for j in neighbors[i]:
        plt.plot(
            [Z[i,0], Z[j,0]],
            [Z[i,1], Z[j,1]],
            color="gray",
            alpha=0.25,
            linewidth=1,
            zorder=1
        )

plt.scatter(
    Z[:,0], Z[:,1],
    s=240, c=palette,
    edgecolors="black", linewidths=1, zorder=3
)

texts = []
for i,n in enumerate(names):
    label = n.split(",")[0]
    texts.append(plt.text(Z[i,0], Z[i,1], label, fontsize=11, weight="bold"))

adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

plt.title("Learned Chess Personality Embedding Space", fontsize=18, weight="bold")
plt.xlabel("Latent Dimension 1", fontsize=13)
plt.ylabel("Latent Dimension 2", fontsize=13)

plt.tight_layout()
plt.savefig("evaluation_results/personality_embeddings.png", dpi=300)
plt.show()

# ----------------------------------------------------
# PRINT NEAREST NEIGHBOURS
# ----------------------------------------------------
print("\nTop Personality Neighbours:\n")
for i,name in enumerate(names):
    close = [names[j] for j in neighbors[i]]
    print(f"{name:25s} -> {', '.join(close)}")
