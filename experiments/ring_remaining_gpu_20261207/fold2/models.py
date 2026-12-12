"""Compact illumination encoders and genuinely fine-tuned ResNet18 experts."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LATENT=16

class IlluminationAE(nn.Module):
    def __init__(self,variational=False):
        super().__init__();self.variational=variational
        self.conv=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(4096,128),nn.ReLU())
        self.mu=nn.Linear(128,LATENT);self.logvar=nn.Linear(128,LATENT) if variational else None
        self.decoder=nn.Sequential(nn.Linear(LATENT,128),nn.ReLU(),nn.Linear(128,4096),nn.ReLU(),nn.Unflatten(1,(64,8,8)),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1),nn.Sigmoid())
    def encode(self,x):return self.mu(self.conv(x))
    def forward(self,x):
        h=self.conv(x);mu=self.mu(h)
        if self.variational:
            lv=self.logvar(h).clamp(-12,8)
            z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if self.training else mu
            return self.decoder(z),mu,lv
        return self.decoder(mu),mu,None

class IDEC(nn.Module):
    def __init__(self,ae,centers,mean,scale):
        super().__init__();self.ae=deepcopy(ae)
        self.centers=nn.Parameter(torch.tensor(centers,dtype=torch.float32))
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(scale,dtype=torch.float32))
    def embedding(self,x):return (self.ae.encode(x)-self.mean)/self.scale
    def forward(self,x):
        zraw=self.ae.encode(x);z=(zraw-self.mean)/self.scale
        distances=(z[:,None,:]-self.centers[None,:,:]).square().sum(-1)
        q=(1+distances).reciprocal();q=q/q.sum(1,keepdim=True)
        return self.ae.decoder(zraw),q,z

class DefectHead(nn.Module):
    def __init__(self,resnet):
        super().__init__();self.layer4=deepcopy(resnet.layer4)
        self.pool=nn.AdaptiveAvgPool2d(1);self.fc=nn.Linear(512,1)
        nn.init.normal_(self.fc.weight,std=.01);nn.init.zeros_(self.fc.bias)
    def forward(self,x):return self.fc(self.pool(self.layer4(x)).flatten(1)).squeeze(1)
    def train(self,mode=True):
        super().train(mode)
        if mode:
            for module in self.modules():
                if isinstance(module,nn.BatchNorm2d):module.eval()
        return self

def trunk_forward(resnet,x):
    x=resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(x))))
    return resnet.layer3(resnet.layer2(resnet.layer1(x)))

@torch.no_grad()
def encode_all(model,x,idec=False,device='cuda'):
    model.eval();out=[]
    for start in range(0,len(x),128):
        batch=x[start:start+128].to(device)
        z=model.embedding(batch) if idec else model.encode(batch)
        out.append(z.cpu().numpy())
    return np.concatenate(out)

@torch.no_grad()
def predict_head(model,features,ids,device='cuda'):
    model.eval();out=[]
    for start in range(0,len(ids),32):
        group=ids[start:start+32]
        x=torch.from_numpy(np.array(features[0,group],dtype=np.float32)).to(device)
        out.extend(model(x).sigmoid().cpu().tolist())
    return np.array(out)
