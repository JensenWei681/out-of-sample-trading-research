"""Price-chart images and the CNN of Jiang, Kelly & Xiu (2023), "(Re-)Imag(in)ing Price Trends", Journal of Finance.

Image (their 20-day design): 64 x 60 pixels, black background, white marks. Each day is 3 pixels wide: open tick on
the left, high-low bar in the middle, close tick on the right. A 20-day moving average line runs through the middle
columns. Prices are scaled so the window's lowest and highest values (lows, highs, moving average) span the top 51
rows; volume bars fill the bottom 12 rows, scaled by the window's largest volume.

CNN (their 20-day model): three blocks of 5x3 convolution, batch norm, leaky ReLU and 2x1 max pooling with 64, 128
and 256 filters (the first with vertical stride 3 and dilation 2), then dropout 0.5 and a linear layer.
One change from the paper: one network predicts both the 5-day and the 20-day direction (two outputs), instead of
one network per horizon, to halve training time."""
import numpy as np
import torch
from torch import nn

H, W, PRICE_ROWS, VOL_ROWS, DAYS = 64, 60, 51, 12, 20


def images(o, h, l, c, v, ends):
    """Images for windows ending at positions `ends` of one stock's daily arrays. Returns (uint8 [n,64,60], valid mask)."""
    ma = np.convolve(np.nan_to_num(c, nan=np.inf), np.ones(DAYS) / DAYS, 'full')[:len(c)]
    ma[:DAYS - 1] = np.nan
    ma[~np.isfinite(ma)] = np.nan
    idx = ends[:, None] + np.arange(-DAYS + 1, 1)[None, :]
    O, Hh, L, C, M, V = (x[idx] for x in (o, h, l, c, ma, v))
    lo = np.minimum(L.min(1), M.min(1))
    hi = np.maximum(Hh.max(1), M.max(1))
    vmax = V.max(1)
    valid = (np.isfinite(np.stack([O, Hh, L, C, M, V])).all((0, 2)) & (hi > lo) & (vmax > 0) & (L <= Hh).all(1))
    n = len(ends)
    img = np.zeros((n, H, W), np.uint8)
    if not valid.any():
        return img, valid
    rng = np.where(valid, hi - lo, 1.0)[:, None]
    lo = np.where(valid, lo, 0.0)[:, None]
    row = lambda x: np.clip(np.rint((PRICE_ROWS - 1) * (1 - (np.nan_to_num(x) - lo) / rng)), 0, PRICE_ROWS - 1).astype(np.int64)
    rO, rH, rL, rC, rM = row(O), row(Hh), row(L), row(C), row(M)
    ni = np.arange(n)[:, None]
    col = 3 * np.arange(DAYS)[None, :]
    img[ni, rO, col] = 255
    img[ni, rC, col + 2] = 255
    for r in range(PRICE_ROWS):  # high-low bars (high has the smaller row number)
        img[:, r, 1::3] |= ((r >= rH) & (r <= rL)).astype(np.uint8) * 255
    img[ni, rM, col + 1] = 255
    for k in (1, 2):  # moving-average line between day centres
        rr = np.rint(rM[:, :-1] + (rM[:, 1:] - rM[:, :-1]) * k / 3).astype(np.int64)
        img[ni, rr, col[:, :-1] + 1 + k] = 255
    vh = np.rint(np.nan_to_num(V / np.where(vmax > 0, vmax, 1)[:, None]) * VOL_ROWS).astype(np.int64)
    for r in range(VOL_ROWS):
        img[:, H - 1 - r, 1::3] |= (vh > r).astype(np.uint8) * 255
    img[~valid] = 0
    return img, valid


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o, first=False):
            conv = (nn.Conv2d(i, o, (5, 3), stride=(3, 1), dilation=(2, 1), padding=(12, 1)) if first
                    else nn.Conv2d(i, o, (5, 3), padding=(2, 1)))
            return nn.Sequential(conv, nn.BatchNorm2d(o), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1)))

        self.features = nn.Sequential(block(1, 64, True), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(256 * 3 * 60, 2))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):  # x: uint8 [n,64,60] -> logits [n,2] for (5-day up, 20-day up)
        return self.head(self.features(x.unsqueeze(1).float() / 255.0))


def predict(models, img, device, batch=4096):
    """Mean predicted probability of an up move, [n,2], over an ensemble."""
    out = np.zeros((len(img), 2), np.float32)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        for i in range(0, len(img), batch):
            x = torch.from_numpy(img[i:i + batch]).to(device)
            out[i:i + batch] = np.mean([torch.sigmoid(m(x).float()).cpu().numpy() for m in models], axis=0)
    return out
