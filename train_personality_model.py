import time, torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from src_dynamic.personality_dataset import PersonalityDataset
from src_dynamic.personality_dynamics_model import PersonalityDynamics

BATCH_SIZE = 4
LR = 1e-3
EPOCHS = 100
PATIENCE = 5
MODEL_PATH = "data/personality_dynamics.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

dataset = PersonalityDataset()

n_total = len(dataset)
n_train = int(0.7 * n_total)
n_val   = int(0.15 * n_total)
n_test  = n_total - n_train - n_val

train_ds, val_ds, test_ds = random_split(dataset,[n_train,n_val,n_test])

train_dl = DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,num_workers=2)
val_dl   = DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False)
test_dl  = DataLoader(test_ds,batch_size=BATCH_SIZE,shuffle=False)

model = PersonalityDynamics().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(),lr=LR)
criterion = torch.nn.MSELoss()

best_val_loss = float("inf")
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    start = time.time()

    loop = tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS} [TRAIN]", leave=False)

    for a,b,d in loop:
        a,b,d = a.to(DEVICE),b.to(DEVICE),d.to(DEVICE)
        color = torch.ones(len(a),1,device=DEVICE)

        pred = model(a,b,d,color)
        loss = criterion(pred,d)

        if torch.isnan(loss):
            print("NaN loss detected. Stopping.")
            exit()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    train_loss /= len(train_dl)

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for a,b,d in tqdm(val_dl, desc=f"Epoch {epoch+1}/{EPOCHS} [VAL]", leave=False):
            a,b,d = a.to(DEVICE),b.to(DEVICE),d.to(DEVICE)
            color = torch.ones(len(a),1,device=DEVICE)
            val_loss += criterion(model(a,b,d,color),d).item()

    val_loss /= len(val_dl)
    elapsed = time.time() - start

    print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f} | {elapsed:.1f}s")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print("  Saved best model")
    else:
        patience_counter += 1
        print(f"  No improvement ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

print("\nTesting best model...")
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

test_loss = 0
with torch.no_grad():
    for a,b,d in test_dl:
        a,b,d = a.to(DEVICE),b.to(DEVICE),d.to(DEVICE)
        color = torch.ones(len(a),1,device=DEVICE)
        test_loss += criterion(model(a,b,d,color),d).item()

test_loss /= len(test_dl)
print(f"Final Test Loss: {test_loss:.4f}")
