import torch
from torch.utils.data import DataLoader
from src.personality_dataset import PersonalityDataset
from src.personality_model import PersonalityVAE

ds = PersonalityDataset()
dl = DataLoader(ds,batch_size=32,shuffle=True)
device = torch.device("cpu")
model = PersonalityVAE().to(device)
opt = torch.optim.Adam(model.parameters(),lr=1e-3)

def kl(mu,logv): return -0.5*(1+logv-mu**2-logv.exp()).mean()

for epoch in range(50):
    for xi,xj,dx in dl:
        xi,xj,dx = xi.to(device),xj.to(device),dx.to(device)
        out,(mui,lvi,muj,lvj,mud,lvd) = model(xi,xj,dx)
        loss = ((out-dx)**2).mean() + kl(mui,lvi)+kl(muj,lvj)+kl(mud,lvd)
        opt.zero_grad(); loss.backward(); opt.step()
    print("epoch",epoch,"loss",loss.item())


torch.save(model.state_dict(), "data/personality_model.pt")
print("Model saved.")
