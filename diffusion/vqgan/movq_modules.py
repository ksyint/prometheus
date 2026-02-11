import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialNorm(nn.Module):
    def __init__(self, f_channels, zq_channels, norm_layer=nn.GroupNorm, freeze_norm_layer=False, add_conv=False, num_groups=32):
        super().__init__()
        self.norm_layer = norm_layer(num_groups=num_groups, num_channels=f_channels, affine=True)
        if freeze_norm_layer:
            self.norm_layer.eval()
            for p in self.norm_layer.parameters():
                p.requires_grad = False
        self.add_conv = add_conv
        self.conv_y = nn.Conv2d(zq_channels, f_channels, 1, 1, 0)
        self.conv_b = nn.Conv2d(zq_channels, f_channels, 1, 1, 0)
        if self.add_conv:
            self.extra_conv = nn.Conv2d(f_channels, f_channels, 1, 1, 0)

    def forward(self, f, zq):
        f_size = f.shape[-2:]
        zq = F.interpolate(zq, size=f_size, mode="nearest")
        norm_f = self.norm_layer(f)
        new_f = norm_f * self.conv_y(zq) + self.conv_b(zq)
        if self.add_conv:
            new_f = self.extra_conv(new_f)
        return new_f


class MOVQResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, conv_shortcut=False, dropout=0.0, zq_ch=None):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = SpatialNorm(in_channels, zq_ch)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.norm2 = SpatialNorm(out_channels, zq_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
            else:
                self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x, zq):
        h = x
        h = self.norm1(h, zq)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h, zq)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)
        return x + h


class MOVQAttnBlock(nn.Module):
    def __init__(self, in_channels, zq_ch=None):
        super().__init__()
        self.in_channels = in_channels
        self.norm = SpatialNorm(in_channels, zq_ch)
        self.q = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.k = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.v = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1, 1, 0)

    def forward(self, x, zq):
        h_ = x
        h_ = self.norm(h_, zq)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)
        k = k.reshape(b, c, h * w)
        w_ = torch.bmm(q, k) * (int(c) ** (-0.5))
        w_ = F.softmax(w_, dim=2)
        v = v.reshape(b, c, h * w)
        h_ = torch.bmm(v, w_.permute(0, 2, 1))
        h_ = h_.reshape(b, c, h, w)
        h_ = self.proj_out(h_)
        return x + h_
