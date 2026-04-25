import json
import os
import random
import time
from dataclasses import dataclass

import numpy as np


SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _skew(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3:
        return 0.0
    mu = float(np.mean(x))
    sig = float(np.std(x))
    if sig == 0.0:
        return 0.0
    m3 = float(np.mean((x - mu) ** 3))
    return m3 / (sig**3)


def build_features(interactions_path: str) -> list[dict]:
    with open(interactions_path, "r") as f:
        interactions = json.load(f)

    rows: list[dict] = []
    for player_pair, games in interactions.items():
        if not games:
            continue

        delta_white_vals = np.concatenate([np.array(g["delta_white"], dtype=np.float32) for g in games])
        delta_black_vals = np.concatenate([np.array(g["delta_black"], dtype=np.float32) for g in games])

        rows.append(
            {
                "pair": player_pair,
                "num_games": len(games),
                "white_mean": float(np.mean(delta_white_vals)),
                "white_std": float(np.std(delta_white_vals)),
                "black_mean": float(np.mean(delta_black_vals)),
                "black_std": float(np.std(delta_black_vals)),
                # kept for completeness / debugging parity with notebook
                "white_skew": _skew(delta_white_vals),
                "black_skew": _skew(delta_black_vals),
                "move_count": int(delta_white_vals.size),
            }
        )

    return rows


def player_disjoint_split(rows: list[dict], seed: int = SEED):
    """
    Replicates interaction_analysis.ipynb split:
    - split players 60/20/20
    - keep only pairs where both players are in same split
    - drop mixed pairs
    """
    pair_keys = [r["pair"] for r in rows]
    pair_to_players = [p.split("__") if "__" in p else [p] for p in pair_keys]
    all_players = sorted({pl for pair in pair_to_players for pl in pair})

    rng = random.Random(seed)
    rng.shuffle(all_players)

    num_players = len(all_players)
    train_cut = int(0.6 * num_players)
    val_cut = int(0.8 * num_players)

    train_players = set(all_players[:train_cut])
    val_players = set(all_players[train_cut:val_cut])
    test_players = set(all_players[val_cut:])

    split = []
    for a, b in pair_to_players:
        if a in train_players and b in train_players:
            split.append("train")
        elif a in val_players and b in val_players:
            split.append("val")
        elif a in test_players and b in test_players:
            split.append("test")
        else:
            split.append("mixed")

    train_idx = np.array([i for i, s in enumerate(split) if s == "train"], dtype=np.int64)
    val_idx = np.array([i for i, s in enumerate(split) if s == "val"], dtype=np.int64)
    test_idx = np.array([i for i, s in enumerate(split) if s == "test"], dtype=np.int64)
    return split, train_idx, val_idx, test_idx


def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    err = reconstructed - original
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    y = original.flatten()
    yhat = reconstructed.flatten()
    denom = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - (np.sum((y - yhat) ** 2) / denom)) if denom > 0 else float("nan")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


class StandardScalerNP:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        X = np.asarray(X, dtype=np.float64)
        return X * self.scale_ + self.mean_


class PCABaselineNP:
    def __init__(self, n_components: int):
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # (k, d)

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0, keepdims=True)
        Xc = X - self.mean_
        # SVD of centered data
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k, :]
        self.n_components = k
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        X = np.asarray(X, dtype=np.float64)
        Xc = X - self.mean_
        return Xc @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.components_ + self.mean_


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(x.dtype)


class MLPAutoEncoderNP:
    """
    Tiny numpy MLP autoencoder (ReLU) with Adam optimizer.
    Kept intentionally small + dependency-free for reproducibility on machines without PyTorch.
    """

    def __init__(self, input_dim: int, hidden: list[int], latent_dim: int, seed: int = SEED):
        h1, h2 = hidden
        rng = np.random.default_rng(seed)

        def w(shape):
            # He init for ReLU-ish
            fan_in = shape[0]
            return rng.normal(0, np.sqrt(2.0 / fan_in), size=shape).astype(np.float64)

        self.W1 = w((input_dim, h1))
        self.b1 = np.zeros((1, h1), dtype=np.float64)
        self.W2 = w((h1, h2))
        self.b2 = np.zeros((1, h2), dtype=np.float64)
        self.W3 = w((h2, latent_dim))
        self.b3 = np.zeros((1, latent_dim), dtype=np.float64)
        self.W4 = w((latent_dim, h2))
        self.b4 = np.zeros((1, h2), dtype=np.float64)
        self.W5 = w((h2, h1))
        self.b5 = np.zeros((1, h1), dtype=np.float64)
        self.W6 = w((h1, input_dim))
        self.b6 = np.zeros((1, input_dim), dtype=np.float64)

        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.W4, self.b4, self.W5, self.b5, self.W6, self.b6]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = _relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _relu(z2)
        z3 = a2 @ self.W3 + self.b3  # latent (linear)
        z4 = z3 @ self.W4 + self.b4
        a4 = _relu(z4)
        z5 = a4 @ self.W5 + self.b5
        a5 = _relu(z5)
        out = a5 @ self.W6 + self.b6  # linear output

        cache = (X, z1, a1, z2, a2, z3, z4, a4, z5, a5, out)
        return out, cache

    def backward(self, cache, d_out: np.ndarray):
        (X, z1, a1, z2, a2, z3, z4, a4, z5, a5, out) = cache
        n = X.shape[0]

        # Output layer
        dW6 = (a5.T @ d_out) / n
        db6 = np.mean(d_out, axis=0, keepdims=True)
        da5 = d_out @ self.W6.T

        dz5 = da5 * _relu_grad(z5)
        dW5 = (a4.T @ dz5) / n
        db5 = np.mean(dz5, axis=0, keepdims=True)
        da4 = dz5 @ self.W5.T

        dz4 = da4 * _relu_grad(z4)
        dW4 = (z3.T @ dz4) / n
        db4 = np.mean(dz4, axis=0, keepdims=True)
        dz3 = dz4 @ self.W4.T

        dW3 = (a2.T @ dz3) / n
        db3 = np.mean(dz3, axis=0, keepdims=True)
        da2 = dz3 @ self.W3.T

        dz2 = da2 * _relu_grad(z2)
        dW2 = (a1.T @ dz2) / n
        db2 = np.mean(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.W2.T

        dz1 = da1 * _relu_grad(z1)
        dW1 = (X.T @ dz1) / n
        db1 = np.mean(dz1, axis=0, keepdims=True)

        grads = [dW1, db1, dW2, db2, dW3, db3, dW4, db4, dW5, db5, dW6, db6]
        return grads

    def adam_step(self, grads: list[np.ndarray], lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            mhat = self.m[i] / (1 - beta1**self.t)
            vhat = self.v[i] / (1 - beta2**self.t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out, _ = self.forward(X)
        return out


@dataclass
class BaselineResult:
    name: str
    config: dict
    metrics: dict


def main():
    set_seed(SEED)

    root = os.path.dirname(os.path.abspath(__file__))
    interactions_path = os.path.join(root, "data", "interactions.json")
    if not os.path.exists(interactions_path):
        raise FileNotFoundError(f"Missing {interactions_path}. Run dataset construction first.")

    out_dir = os.path.join(root, "evaluation_results")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    print("[1/6] Loading interactions and building feature rows...")
    rows = build_features(interactions_path)
    print(f"      Built {len(rows):,} interaction rows in {time.time()-t0:.1f}s")

    # Match the notebook’s 5D feature vector
    feature_cols = ["num_games", "white_mean", "white_std", "black_mean", "black_std"]
    X = np.array([[r[c] for c in feature_cols] for r in rows], dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Split (player-disjoint) and fit scaler only on train
    print("[2/6] Creating player-disjoint split (60/20/20; dropping mixed pairs)...")
    _, train_idx, val_idx, test_idx = player_disjoint_split(rows, seed=SEED)
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    print(f"      Split sizes: train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}")

    scaler = StandardScalerNP().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    print("[3/6] Standardized features using train-only mean/std.")

    # IMPORTANT: for meaningful baselines, enforce an actual bottleneck (< input_dim=5).
    # You can override via env var BASELINE_LATENT_DIM, but we still clamp to [1, input_dim-1].
    input_dim = X_train_scaled.shape[1]
    latent_dim = int(os.environ.get("BASELINE_LATENT_DIM", "3"))
    latent_dim = max(1, min(latent_dim, input_dim - 1))
    print(f"[3.5/6] Using baseline bottleneck latent_dim={latent_dim} (input_dim={input_dim}).")

    results: list[BaselineResult] = []

    # -------------------------
    # Baseline 1: Linear (PCA)
    # -------------------------
    print(f"[4/6] Fitting PCA baseline (n_components={latent_dim})...")
    pca = PCABaselineNP(n_components=latent_dim).fit(X_train_scaled)
    test_recon_scaled = pca.inverse_transform(pca.transform(X_test_scaled))
    test_recon_orig = scaler.inverse_transform(test_recon_scaled)
    test_orig = X_test
    results.append(
        BaselineResult(
            name="PCA (linear baseline)",
            config={"n_components": int(pca.n_components), "scaler": "StandardScaler(train-only)", "split": "player-disjoint (60/20/20, drop mixed)"},
            metrics=compute_metrics(test_orig, test_recon_orig),
        )
    )

    # -------------------------
    # Baseline 2: MLP Autoencoder (numpy)
    # -------------------------
    print(f"[5/6] Training MLP autoencoder baseline (numpy) with early stopping...")
    hidden = [128, 64]
    ae = MLPAutoEncoderNP(input_dim=X_train_scaled.shape[1], hidden=hidden, latent_dim=latent_dim, seed=SEED)

    best_val = float("inf")
    patience = 10
    patience_ctr = 0
    best_params = None

    def mse_np(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean((a - b) ** 2))

    max_epochs = int(os.environ.get("BASELINE_MAX_EPOCHS", "200"))
    batch_size = int(os.environ.get("BASELINE_BATCH_SIZE", "512"))
    lr = float(os.environ.get("BASELINE_LR", "1e-3"))
    n_train = X_train_scaled.shape[0]

    for epoch in range(max_epochs):
        epoch_t0 = time.time()
        # shuffle
        perm = np.random.permutation(n_train)
        Xs = X_train_scaled[perm]

        for i in range(0, n_train, batch_size):
            xb = Xs[i : i + batch_size]
            pred, cache = ae.forward(xb)
            d_out = (2.0 * (pred - xb)).astype(np.float64)  # d/dy MSE (mean handled inside backward via /n)
            grads = ae.backward(cache, d_out)
            ae.adam_step(grads, lr=lr)

        # val
        val_pred = ae.predict(X_val_scaled)
        val_loss = mse_np(val_pred, X_val_scaled)

        # periodic progress so it doesn't look stuck
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"      epoch {epoch+1:03d}/{max_epochs} | val_mse_scaled={val_loss:.6f} | "
                f"best={best_val:.6f} | patience={patience_ctr}/{patience} | {time.time()-epoch_t0:.1f}s"
            )

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            patience_ctr = 0
            best_params = [p.copy() for p in ae.params]
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"      Early stopping triggered at epoch {epoch+1} (best val_mse_scaled={best_val:.6f}).")
                break

    if best_params is not None:
        for p, bp in zip(ae.params, best_params):
            p[:] = bp

    test_recon_scaled = ae.predict(X_test_scaled)
    test_recon_orig = scaler.inverse_transform(test_recon_scaled)
    results.append(
        BaselineResult(
            name="MLP Autoencoder baseline",
            config={"hidden": hidden, "latent_dim": int(latent_dim), "epochs_ran": int(epoch + 1), "best_val_mse_scaled": float(best_val), "impl": "numpy+adam"},
            metrics=compute_metrics(X_test, test_recon_orig),
        )
    )

    # Write CSV summary (no pandas dependency)
    out_csv = os.path.join(out_dir, "baseline_comparison.csv")
    header = ["model", "test_MSE", "test_RMSE", "test_MAE", "test_R2", "config_json"]
    with open(out_csv, "w") as f:
        f.write(",".join(header) + "\n")
        for r in results:
            row = [
                r.name.replace(",", " "),
                str(r.metrics["MSE"]),
                str(r.metrics["RMSE"]),
                str(r.metrics["MAE"]),
                str(r.metrics["R2"]),
                json.dumps(r.config).replace(",", ";"),
            ]
            f.write(",".join(row) + "\n")

    # Also write a paper-friendly JSON
    out_json = os.path.join(out_dir, "baseline_comparison.json")
    with open(out_json, "w") as f:
        json.dump({"seed": SEED, "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)), "results": [r.__dict__ for r in results]}, f, indent=2)

    # Paper-ready snippet
    paper_txt = os.path.join(out_dir, "baseline_paper_text.txt")
    with open(paper_txt, "w") as f:
        f.write("Baselines. To contextualize the VAE reconstruction results, we report two deterministic baselines on the same player-disjoint train/val/test split (60/20/20 at player level; mixed player pairs dropped) and the same 5D interaction feature vector (num_games, white_mean, white_std, black_mean, black_std). ")
        f.write("We use (i) a linear baseline based on PCA reconstruction (equivalently, linear autoencoder), and (ii) an MLP autoencoder trained with early stopping on validation MSE. ")
        f.write("All metrics are reported after inverse-transforming back to the original feature scale.\n\n")
        for r in results:
            m = r.metrics
            f.write(f"- {r.name}: MSE={m['MSE']:.6f}, RMSE={m['RMSE']:.6f}, MAE={m['MAE']:.6f}, R2={m['R2']:.6f}\n")

    print("Wrote", out_csv)
    print("Wrote", out_json)
    print("Wrote", paper_txt)
    print(f"[6/6] Done in {time.time()-t0:.1f}s total.")
    for r in results:
        print("\n", r.name)
        for k, v in r.metrics.items():
            print(f"  {k}: {v:.6f}")


if __name__ == "__main__":
    main()

