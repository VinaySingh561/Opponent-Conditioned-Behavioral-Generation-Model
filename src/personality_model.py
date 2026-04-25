import torch, torch.nn as nn

LATENT = 8
DIM = 20

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM,64),nn.ReLU(),nn.Linear(64,16))
    def forward(self,x):
        mu,logv = self.net(x).chunk(2,-1)
        return mu, logv

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3*LATENT,64),nn.ReLU(),nn.Linear(64,DIM))
    def forward(self,z): return self.net(z)

class PersonalityVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.dec = Decoder()

    def sample(self,mu,logv):
        std = torch.exp(0.5*logv)
        return mu + std*torch.randn_like(std)

    def forward(self,xi,xj,dx):
        mui,logvi = self.enc(xi)
        muj,logvj = self.enc(xj)
        mud,logvd = self.enc(dx)
        zi,zj,zd = self.sample(mui,logvi),self.sample(muj,logvj),self.sample(mud,logvd)
        xhat = self.dec(torch.cat([zi,zj,zd],-1))
        return xhat,(mui,logvi,muj,logvj,mud,logvd)
