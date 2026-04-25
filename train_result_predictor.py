import time
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.result_dataset import ResultDataset
from src.result_model import WinPredictor

# --------------------------------------------------
# Device & Precision
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

print(f"Using device: {device}")
print(f"AMP enabled: {use_amp}")

scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# --------------------------------------------------
# Dataset & DataLoaders
# --------------------------------------------------
ds = ResultDataset()
n = len(ds)

n_train = int(0.8 * n)
n_val   = int(0.1 * n)
n_test  = n - n_train - n_val

train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test])

BATCH_SIZE = 8                  # small batch
ACCUM_STEPS = 4                 # effective batch = 32
PRINT_EVERY_SAMPLES = 500

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=1,
    pin_memory=(device.type == "cuda")
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=1
)

test_dl = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=1
)

# --------------------------------------------------
# Model, Optimizer, Loss
# --------------------------------------------------
model = WinPredictor().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.BCEWithLogitsLoss()

# --------------------------------------------------
# Training Settings
# --------------------------------------------------
EPOCHS = 20
patience = 3
best_val = float("inf")
stall = 0

# --------------------------------------------------
# Training Loop
# --------------------------------------------------
for epoch in range(EPOCHS):
    model.train()
    t0 = time.time()

    train_loss = 0.0
    sample_count = 0
    opt.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(train_dl), total=len(train_dl), desc=f"Epoch {epoch}")

    for i, (Sa, Sb, D, elo, y) in pbar:
        bs = y.size(0)
        sample_count += bs

        Sa = Sa.to(device, non_blocking=True)
        Sb = Sb.to(device, non_blocking=True)
        D  = D.to(device, non_blocking=True)
        elo = elo.to(device, non_blocking=True)
        y  = y.to(device, non_blocking=True)

        # -------- Forward (AMP-safe) --------
        with torch.cuda.amp.autocast(enabled=use_amp):
            p = model(Sa, Sb, D, elo)
            loss = loss_fn(p, y) / ACCUM_STEPS

        # -------- Backward --------
        scaler.scale(loss).backward()

        # -------- Optimizer step (gradient accumulation) --------
        if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == len(train_dl):
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        train_loss += loss.item() * ACCUM_STEPS

        # -------- Print every 500 samples --------
        if sample_count % PRINT_EVERY_SAMPLES < bs:
            pbar.set_postfix({
                "samples": sample_count,
                "loss": f"{loss.item() * ACCUM_STEPS:.4f}"
            })

    train_loss /= len(train_dl)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for Sa, Sb, D, elo, y in val_dl:
            Sa = Sa.to(device)
            Sb = Sb.to(device)
            D  = D.to(device)
            elo = elo.to(device)
            y  = y.to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                val_loss += loss_fn(model(Sa, Sb, D, elo), y).item()

    val_loss /= len(val_dl)

    # --------------------------------------------------
    # Profiling Info
    # --------------------------------------------------
    epoch_time = time.time() - t0
    samples_per_sec = n_train / epoch_time

    if device.type == "cuda":
        mem_mb = torch.cuda.max_memory_allocated() / 1024**2
        torch.cuda.reset_peak_memory_stats()
        mem_info = f"| GPU Mem {mem_mb:.0f} MB"
    else:
        mem_info = ""

    print(
        f"Epoch {epoch} | "
        f"Train {train_loss:.4f} | "
        f"Val {val_loss:.4f} | "
        f"{samples_per_sec:.1f} samples/s | "
        f"{epoch_time:.1f}s {mem_info}"
    )

    # --------------------------------------------------
    # Early Stopping
    # --------------------------------------------------
    if val_loss < best_val:
        best_val = val_loss
        stall = 0
        torch.save(model.state_dict(), "data/result_predictor_transformer.pt")
        print("New best model saved.")
    else:
        stall += 1
        if stall >= patience:
            print("Early stopping triggered.")
            break

# --------------------------------------------------
# Testing
# --------------------------------------------------
model.load_state_dict(torch.load("data/result_predictor_transformer.pt", map_location=device))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for Sa, Sb, D, elo, y in tqdm(test_dl, desc="Testing"):
        Sa = Sa.to(device)
        Sb = Sb.to(device)
        D  = D.to(device)
        elo = elo.to(device)
        y  = y.to(device)

        with torch.cuda.amp.autocast(enabled=use_amp):
            p = torch.sigmoid(model(Sa, Sb, D, elo))

        pred = (p > 0.5).float()
        correct += (pred == y).sum().item()
        total += y.size(0)

print(f"TEST ACCURACY: {correct / total:.3f}")
