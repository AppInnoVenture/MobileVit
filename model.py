import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionBlock(nn.Module):
    def __init__(self, in1, in2, out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in1 + in2, out, 3, padding=1, bias=False),
            nn.BatchNorm2d(out),
            nn.ReLU(inplace=True),

            nn.Conv2d(out, out, 3, padding=1, bias=False),
            nn.BatchNorm2d(out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        return self.conv(torch.cat([x, skip], dim=1))


class ResidualConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),

            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b)
        )
        self.s = nn.Conv2d(a, b, 1, bias=False) if a != b else nn.Identity()

    def forward(self, x):
        return torch.relu(self.c(x) + self.s(x))


class EdgeHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(c, c//2, 3, padding=1),
            nn.BatchNorm2d(c//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c//2, 1, 1)
        )

    def forward(self, x):
        return self.head(x)


class MobileViTSeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("mobilevitv2_050", pretrained=True, features_only=True)
        c1,c2,c3,c4,c5 = self.encoder.feature_info.channels()

        self.reduce = ResidualConv(c5, 256)

        self.f4 = FusionBlock(256, c4, 256)
        self.f3 = FusionBlock(256, c3, 128)
        self.f2 = FusionBlock(128, c2, 64)
        self.f1 = FusionBlock(64,  c1, 32)

        self.out = nn.Conv2d(32, 1, 1)

        # auxiliary edge head
        self.edge = EdgeHead(128)

    def forward(self, x):
        f1,f2,f3,f4,f5 = self.encoder(x)
        x = self.reduce(f5)

        x = nn.functional.interpolate(x, size=f4.shape[2:], mode="bilinear", align_corners=False)
        x = self.f4(x,f4)

        x = nn.functional.interpolate(x, size=f3.shape[2:], mode="bilinear", align_corners=False)
        x = self.f3(x,f3)

        aux = self.edge(x)   # deep supervision

        x = nn.functional.interpolate(x, size=f2.shape[2:], mode="bilinear", align_corners=False)
        x = self.f2(x,f2)

        x = nn.functional.interpolate(x, size=f1.shape[2:], mode="bilinear", align_corners=False)
        x = self.f1(x,f1)

        out = nn.functional.interpolate(self.out(x),(512,512), mode="bilinear", align_corners=False)

        return out, nn.functional.interpolate(aux,(512,512), mode="bilinear", align_corners=False)
