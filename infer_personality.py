import torch
from src.personality_model import PersonalityVAE
from src.personality_dataset import PersonalityDataset

ds = PersonalityDataset()
model = PersonalityVAE().to("cpu")
model.load_state_dict(torch.load("data/personality_model.pt", map_location="cpu"))
model.eval()

i = 0  # index of matchup

xi, xj, dx = ds[i]

with torch.no_grad():
    out, _ = model(xi.unsqueeze(0), xj.unsqueeze(0), dx.unsqueeze(0))

print("Predicted personality shift vector:")
print(out.squeeze().numpy())
print("Actual personality shift vector:")
print(dx.numpy())