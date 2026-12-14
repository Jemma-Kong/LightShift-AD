"""Fresh PyTorch implementations. No external weights or run-time downloads."""
import torch
from torch import nn
from torch.nn import functional as F
from ringdata import ARMS


def head(channels):
    final=nn.Conv2d(channels,1,1)
    nn.init.constant_(final.bias,-2.)
    return final


def local():
    # Same order, dilation, biases, initializations and state keys as 12 Dec.
    layers=[]
    inputs=20
    for d in (1,1,2,2,1):
        layers.extend([nn.Conv2d(inputs,16,3,padding=d,dilation=d),nn.LeakyReLU(.1,inplace=True)])
        inputs=16
    return nn.Sequential(*layers,head(16))


def conv(a,b,k=3,d=1):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=d*(k//2),dilation=d,bias=False),
                         nn.BatchNorm2d(b),nn.ReLU(inplace=True))


def pair(a,b):
    return nn.Sequential(conv(a,b),conv(b,b))


class UNet(nn.Module):
    """Padded U-Net, base width 32, four pools, transposed conv + skip concatenation."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleList(pair(a,b) for a,b in zip((20,32,64,128,256),(32,64,128,256,512)))
        self.up=nn.ModuleList(nn.ConvTranspose2d(b*2,b,2,2) for b in (256,128,64,32))
        self.decoder=nn.ModuleList(pair(2*b,b) for b in (256,128,64,32))
        self.output=head(32)

    def forward(self,x):
        skips=[]
        for i,layer in enumerate(self.encoder):
            x=layer(F.max_pool2d(x,2) if i else x)
            if i<4:
                skips.append(x)
        for up,block,skip in zip(self.up,self.decoder,reversed(skips)):
            x=block(torch.cat((skip,up(x)),dim=1))
        return self.output(x)


def resize(x,shape):
    return F.interpolate(x,size=shape,mode="bilinear",align_corners=False)


class DeepLabV3Plus(nn.Module):
    """OS16 ResNet-50, 5-branch ASPP, low-level OS4 skip and stride-four decoder."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50
        r=resnet50(weights=None,replace_stride_with_dilation=[False,False,True])
        stem=nn.Conv2d(20,64,7,2,3,bias=False)
        nn.init.kaiming_normal_(stem.weight,mode="fan_out",nonlinearity="relu")
        self.shallow=nn.Sequential(stem,r.bn1,r.relu,r.maxpool,r.layer1)
        self.deep=nn.Sequential(r.layer2,r.layer3,r.layer4)
        # 256-square training crops have a 16x16 deep grid. Use rates 3/6/9.
        self.branches=nn.ModuleList([conv(2048,256,1)]+[conv(2048,256,3,d) for d in (3,6,9)])
        self.global_context=nn.Sequential(nn.AdaptiveAvgPool2d(1),conv(2048,256,1))
        self.project=nn.Sequential(conv(5*256,256,1),nn.Dropout(.1))
        self.reduce=conv(256,48,1)
        self.decoder=nn.Sequential(conv(304,256),conv(256,256),head(256))

    def forward(self,x):
        low=self.shallow(x)
        z=self.deep(low)
        parts=[layer(z) for layer in self.branches]+[resize(self.global_context(z),z.shape[-2:])]
        z=self.project(torch.cat(parts,dim=1))
        fused=torch.cat((self.reduce(low),resize(z,low.shape[-2:])),dim=1)
        return resize(self.decoder(fused),x.shape[-2:])


def model(arm):
    if arm not in ARMS:
        raise KeyError(arm)
    net=local() if arm=="ours10" else (UNet() if arm.startswith("unet") else DeepLabV3Plus())
    return net.to(memory_format=torch.channels_last)
