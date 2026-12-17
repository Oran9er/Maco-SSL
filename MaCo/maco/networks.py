import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2d(nn.Module):
    def __init__(self, cin, cout, p=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(inplace=True),
            nn.Dropout(p),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class Encoder2d(nn.Module):
    def __init__(self, in_ch, ch, drop=(0.05, 0.1, 0.2, 0.3, 0.5)):
        super().__init__()
        self.inc = ConvBlock2d(in_ch, ch[0], drop[0])
        self.downs = nn.ModuleList(
            [nn.Sequential(nn.MaxPool2d(2), ConvBlock2d(ch[i], ch[i + 1], drop[i + 1])) for i in range(4)])

    def forward(self, x):
        feats = [self.inc(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))
        return feats


class Up2d(nn.Module):
    def __init__(self, cin, cskip):
        super().__init__()
        self.reduce = nn.Conv2d(cin, cskip, 1)
        self.conv = ConvBlock2d(cskip * 2, cskip)

    def forward(self, x, skip):
        x = F.interpolate(self.reduce(x), size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([skip, x], 1))


class Decoder2d(nn.Module):
    def __init__(self, ch, n_cls):
        super().__init__()
        self.ups = nn.ModuleList([Up2d(ch[4 - i], ch[3 - i]) for i in range(4)])
        self.out = nn.Conv2d(ch[0], n_cls, 3, padding=1)

    def forward(self, feats):
        x = feats[4]
        for i, up in enumerate(self.ups):
            x = up(x, feats[3 - i])
        return self.out(x), x


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_cls=4, base=16, aux_drop=0.5):
        super().__init__()
        ch = [base * 2 ** i for i in range(5)]
        self.encoder = Encoder2d(in_ch, ch)
        self.decoder = Decoder2d(ch, n_cls)
        self.aux_decoder = Decoder2d(ch, n_cls)
        self.aux_drop = aux_drop
        self.feat_dim = ch[0]

    def forward(self, x, aux=True):
        feats = self.encoder(x)
        logits, feat = self.decoder(feats)
        out = {'logits': logits, 'feat': feat}
        if aux:
            out['aux_logits'] = self.aux_decoder([F.dropout(f, self.aux_drop, self.training) for f in feats])[0]
        return out


def _cbr3d(cin, cout, k=3, s=1, p=1):
    return [nn.Conv3d(cin, cout, k, s, p), nn.BatchNorm3d(cout), nn.ReLU(inplace=True)]


class Stage3d(nn.Module):
    def __init__(self, n, cin, cout):
        super().__init__()
        layers = []
        for i in range(n):
            layers += _cbr3d(cin if i == 0 else cout, cout)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def down3d(cin, cout):
    return nn.Sequential(*_cbr3d(cin, cout, 2, 2, 0))


def up3d(cin, cout):
    return nn.Sequential(nn.ConvTranspose3d(cin, cout, 2, 2), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class VNetDecoder(nn.Module):
    def __init__(self, nf, n_cls):
        super().__init__()
        self.up5, self.b6 = up3d(nf * 16, nf * 8), Stage3d(3, nf * 8, nf * 8)
        self.up6, self.b7 = up3d(nf * 8, nf * 4), Stage3d(3, nf * 4, nf * 4)
        self.up7, self.b8 = up3d(nf * 4, nf * 2), Stage3d(2, nf * 2, nf * 2)
        self.up8, self.b9 = up3d(nf * 2, nf), Stage3d(1, nf, nf)
        self.out = nn.Conv3d(nf, n_cls, 1)

    def forward(self, feats):
        x1, x2, x3, x4, x5 = feats
        x = self.b6(self.up5(x5) + x4)
        x = self.b7(self.up6(x) + x3)
        x = self.b8(self.up7(x) + x2)
        x = self.b9(self.up8(x) + x1)
        return self.out(x), x


class VNet(nn.Module):
    def __init__(self, in_ch=1, n_cls=2, base=16, aux_drop=0.5):
        super().__init__()
        nf = base
        self.b1 = Stage3d(1, in_ch, nf)
        self.d1, self.b2 = down3d(nf, nf * 2), Stage3d(2, nf * 2, nf * 2)
        self.d2, self.b3 = down3d(nf * 2, nf * 4), Stage3d(3, nf * 4, nf * 4)
        self.d3, self.b4 = down3d(nf * 4, nf * 8), Stage3d(3, nf * 8, nf * 8)
        self.d4, self.b5 = down3d(nf * 8, nf * 16), Stage3d(3, nf * 16, nf * 16)
        self.decoder = VNetDecoder(nf, n_cls)
        self.aux_decoder = VNetDecoder(nf, n_cls)
        self.aux_drop = aux_drop
        self.feat_dim = nf

    def encode(self, x):
        x1 = self.b1(x)
        x2 = self.b2(self.d1(x1))
        x3 = self.b3(self.d2(x2))
        x4 = self.b4(self.d3(x3))
        x5 = self.b5(self.d4(x4))
        return [x1, x2, x3, x4, x5]

    def forward(self, x, aux=True):
        feats = self.encode(x)
        logits, feat = self.decoder(feats)
        out = {'logits': logits, 'feat': feat}
        if aux:
            out['aux_logits'] = self.aux_decoder([F.dropout(f, self.aux_drop, self.training) for f in feats])[0]
        return out


def build_model(cfg):
    m = cfg['model']
    net = UNet if cfg['dims'] == 2 else VNet
    return net(m.get('in_ch', 1), cfg['n_cls'], m.get('base', 16), m.get('aux_drop', 0.5))
