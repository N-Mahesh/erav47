import math, time, random, os
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm




import albumentations as A
from albumentations.pytorch import ToTensorV2




# Reproducibility
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True




DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'




# CIFAR-10 stats
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)
@torch.no_grad()
def topk_accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def receptive_field(layers):
    """
    layers: list of tuples (kernel_size, stride, dilation)
    Returns: (rf, total_stride)
    """
    rf = 1
    stride_total = 1
    for k, s, d in layers:
        k_eff = (k - 1) * d + 1
        rf = rf + (k_eff - 1) * stride_total
        stride_total *= s
    return rf, stride_total
class AlbumentationsWrapper(torch.utils.data.Dataset):
    def __init__(self, base_ds, transform):
        self.ds = base_ds
        self.transform = transform


    def __len__(self): return len(self.ds)


    def __getitem__(self, idx):
        img, target = self.ds[idx]
        img = np.array(img)  # PIL -> HWC numpy
        if self.transform is not None:
            img = self.transform(image=img)['image']
        return img, target


def build_train_aug(mean_rgb=CIFAR10_MEAN, std_rgb=CIFAR10_STD,
                    flip_p=0.5, rotate_limit=5, shift_limit=0.0625, scale_limit=0.1):
    # Albumentations: CoarseDropout fill_value expects 0..255 (pre-normalization).
    mean_255 = tuple(int(round(m * 255.0)) for m in mean_rgb)


    # NOTE: The original spec listed max_width=1 but min_width=16 (inconsistent).
    # We follow 16×16 holes (fits CIFAR-10, matches rest of spec).
    return A.Compose([
        A.HorizontalFlip(p=flip_p),
        A.ShiftScaleRotate(shift_limit=shift_limit, scale_limit=scale_limit, rotate_limit=rotate_limit,
                           border_mode=0, p=0.9),
        A.CoarseDropout(
            max_holes=1, max_height=16, max_width=16,
            min_holes=1, min_height=16, min_width=16,
            fill_value=mean_255, mask_fill_value=None, p=0.5
        ),
        A.Normalize(mean=mean_rgb, std=std_rgb),
        ToTensorV2(),
    ])


def build_test_aug(mean_rgb=CIFAR10_MEAN, std_rgb=CIFAR10_STD):
    return A.Compose([
        A.Normalize(mean=mean_rgb, std=std_rgb),
        ToTensorV2(),
    ])


def get_cifar10_loaders(data_root='./data', batch_size=128, num_workers=2, augment='strong'):
    train_tf = build_train_aug() if augment == 'strong' else build_test_aug()
    test_tf  = build_test_aug()


    train_raw = datasets.CIFAR10(root=data_root, train=True, download=True)
    test_raw  = datasets.CIFAR10(root=data_root, train=False, download=True)


    train_ds = AlbumentationsWrapper(train_raw, train_tf)
    test_ds  = AlbumentationsWrapper(test_raw, test_tf)


    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_ld  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_ld, test_ld
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                                   padding=padding, dilation=dilation, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class C1C2C3C40(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, 2, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True),  # stride-2 #1


            # Block 2
            DepthwiseSeparableConv(48, 48, 3, 1, 1),  # DS conv
            nn.Conv2d(48, 48, 3, 1, 2, dilation=2, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True),  # dilated
            nn.Conv2d(48, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True),  # stride-2 #2


            # Block 3
            nn.Conv2d(72, 72, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True),
            nn.Conv2d(72, 72, 3, 1, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True),
            nn.Conv2d(72, 96, 3, 2, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),  # stride-2 #3


            # Block 4 (C4-0): DS + dilation to boost RF
            DepthwiseSeparableConv(96, 96, 3, 1, padding=2, dilation=2),  # dilated DS conv
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(96, num_classes, bias=False)


        # RF sanity check (theoretical)
        rf, out_stride = receptive_field([
            (3,1,1), (3,1,1), (3,2,1),   # c1a, c1b, c1s2
            (3,1,1),                     # ds2 (depthwise part ~3x3) approximated as 3x3
            (3,1,2),                     # dilated d=2
            (3,2,1),                     # c2s2
            (1,1,1), (3,1,1),            # 1x1, then 3x3
            (3,2,1),                     # c3s2
            (3,1,2)                      # ds3_dil depthwise approx
        ])
        assert rf > 44, f"RF must be > 44; got {rf}"
        self._rf = rf
        self._out_stride = out_stride


    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class C1C2C3C40_DilatedOnly(nn.Module):
    def __init__(self, num_classes=10, base=32):
        super().__init__()
        ch = base
        ops = []
        ops += [nn.Conv2d(3, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        dilations = [1,2,3,4,5,6,7,8,9]
        for i, d in enumerate(dilations, start=1):
            if i % 2 == 0:
                ops += [DepthwiseSeparableConv(ch, ch, kernel_size=3, stride=1, padding=d, dilation=d)]
            else:
                ops += [nn.Conv2d(ch, ch, 3, 1, d, dilation=d, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*ops)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ch, num_classes, bias=False)
        rf, _ = receptive_field([(3,1,1)] + [(3,1,d) for d in dilations])
        assert rf > 44
        self._rf = rf
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
class Trainer:
    def __init__(self, model, device, criterion=None, optimizer=None, scheduler=None, mixup_alpha=0.0):
        self.model = model
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss(label_smoothing=0.05)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.mixup_alpha = mixup_alpha


    def _mixup(self, x, y, alpha):
        if alpha <= 0.0: return x, y, None
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
        bs = x.size(0)
        index = torch.randperm(bs, device=x.device)
        mixed_x = lam * x + (1 - lam) * x[index, :]
        return mixed_x, (y, y[index], lam), lam


    def _criterion(self, pred, target):
        if isinstance(target, tuple):
            y_a, y_b, lam = target
            return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)
        return self.criterion(pred, target)


    def train_one_epoch(self, loader, epoch):
        self.model.train()
        total_loss, total_top1, n = 0.0, 0.0, 0
        for x, y in tqdm(loader, desc=f"train {epoch}"):
            x, y = x.to(self.device), y.to(self.device)
            if self.mixup_alpha > 0.0:
                x, (y_a, y_b, lam), _ = self._mixup(x, y, self.mixup_alpha)
                y_mix = (y_a, y_b, lam)
            else:
                y_mix = y


            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self._criterion(out, y_mix)
            loss.backward()
            self.optimizer.step()


            top1 = topk_accuracy(out.detach(), y, topk=(1,))[0].item()
            bs = x.size(0)
            total_loss += loss.item() * bs
            total_top1 += top1 * bs
            n += bs


        if self.scheduler and not hasattr(self.scheduler, 'batch_step'):
            self.scheduler.step()


        return total_loss / n, total_top1 / n


    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss, total_top1, n = 0.0, 0.0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            out = self.model(x)
            loss = self.criterion(out, y)
            top1 = topk_accuracy(out, y, topk=(1,))[0].item()
            bs = x.size(0)
            total_loss += loss.item() * bs
            total_top1 += top1 * bs
            n += bs
        return total_loss / n, total_top1 / n
# --- Config ---
DATA_ROOT   = './data'
EPOCHS      = 150          
BATCH_SIZE  = 128
LR          = 0.1
WD          = 5e-4
OPT         = 'sgd'   
COSINE      = True
MIXUP_ALPHA = 0.0          
AUGMENT     = 'strong'  


# --- Data ---
train_loader, test_loader = get_cifar10_loaders(DATA_ROOT, BATCH_SIZE, num_workers=2, augment=AUGMENT)


# --- Model ---
use_bonus_dilated_only = False  
model = (C1C2C3C40_DilatedOnly(num_classes=10) if use_bonus_dilated_only else C1C2C3C40(num_classes=10)).to(DEVICE)
params = count_params(model)
print(f"Params: {params:,d} | Theoretical RF: {getattr(model, '_rf', 'n/a')} | Device: {DEVICE}")
assert params < 200_000, "Param budget exceeded!"


# --- Optimizer & Scheduler ---
if OPT.lower() == 'sgd':
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WD, nesterov=True)
else:
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)


if COSINE:
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
else:
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(EPOCHS*0.5), int(EPOCHS*0.75)], gamma=0.2)


# --- Trainer ---
trainer = Trainer(model, DEVICE, optimizer=optimizer, scheduler=scheduler, mixup_alpha=MIXUP_ALPHA)


best_acc = 0.0
for epoch in range(1, EPOCHS+1):
    tr_loss, tr_acc = trainer.train_one_epoch(train_loader, epoch)
    te_loss, te_acc = trainer.evaluate(test_loader)
    best_acc = max(best_acc, te_acc)
    print(f"Epoch {epoch:03d}: train_loss={tr_loss:.4f} acc={tr_acc:.2f}% | "
          f"val_loss={te_loss:.4f} acc={te_acc:.2f}% | best={best_acc:.2f}%")


print("Training complete.")
print(f"Best test acc: {best_acc:.2f}%")












