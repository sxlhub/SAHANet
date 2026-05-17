import argparse
import csv
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def optional_path(value):
    if value in (None, "", "none", "None", "NULL", "null"):
        return None
    return value


def first_existing(data, names, required=True):
    for name in names:
        if name in data:
            return data[name]
    if required:
        raise KeyError(f"None of these fields were found: {names}")
    return None


def load_labelled(path):
    data = loadmat(path)
    x = first_existing(data, ["X", "x", "spectra", "X_train", "Train_x"]).astype(np.float32)
    y = first_existing(data, ["Y", "y", "labels", "Y_train", "Train_y"]).reshape(-1, 1).astype(np.float32)
    return x, y


def load_unlabelled(path):
    data = loadmat(path)
    x = first_existing(data, ["X", "x", "spectra", "X_train", "Train_x"]).astype(np.float32)
    return x


def load_target_labelled(path):
    data = loadmat(path)
    x_cal = first_existing(data, ["X_cal", "X_train", "X", "x", "spectra"]).astype(np.float32)
    y_cal = first_existing(data, ["Y_cal", "Y_train", "Y", "y", "labels"]).reshape(-1, 1).astype(np.float32)
    x_val = first_existing(data, ["X_val", "X_valid", "Val_x"], required=False)
    y_val = first_existing(data, ["Y_val", "Y_valid", "Val_y"], required=False)
    x_test = first_existing(data, ["X_test", "Test_x"], required=False)
    y_test = first_existing(data, ["Y_test", "Test_y"], required=False)
    if x_val is not None:
        x_val = x_val.astype(np.float32)
        y_val = y_val.reshape(-1, 1).astype(np.float32)
    if x_test is not None:
        x_test = x_test.astype(np.float32)
        y_test = y_test.reshape(-1, 1).astype(np.float32)
    return x_cal, y_cal, x_val, y_val, x_test, y_test


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
        "r": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "rpd": float(np.std(y_true, ddof=1) / rmse),
    }


def make_loader(x, y, batch_size, shuffle):
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
        )

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x).squeeze(-1))
        maxv = self.mlp(self.max_pool(x).squeeze(-1))
        return x * torch.sigmoid(avg + maxv).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv, _ = torch.max(x, dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, maxv], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.cbam = CBAM(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        return self.relu(out + identity)


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class SAHANet(nn.Module):
    def __init__(self, in_channels=1, feature_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResidualBlock(64, 128)
        self.res2 = ResidualBlock(128, 128)
        self.res3 = ResidualBlock(128, feature_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim // 2, 1),
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Sigmoid(),
        )

    def extract_features(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return torch.flatten(self.pool(x), 1)

    def forward(self, x, alpha=1.0):
        feat = self.extract_features(x)
        pred = self.regressor(feat)
        dom = self.domain_classifier(GradientReverse.apply(feat, alpha))
        return pred, dom, feat


class HistogramNormAlignment(nn.Module):
    def __init__(self, bins=100, min_val=0.0, max_val=20.0, sigma=0.1):
        super().__init__()
        self.register_buffer("centers", torch.linspace(min_val, max_val, bins))
        self.sigma = sigma

    def soft_histogram(self, norms):
        dist = -((norms[:, None] - self.centers[None, :]) ** 2) / (2 * self.sigma ** 2)
        weights = torch.softmax(dist, dim=1)
        hist = weights.mean(dim=0)
        return hist / hist.sum().clamp_min(1e-8)

    def forward(self, source_features, target_features):
        source_norm = torch.linalg.vector_norm(source_features, ord=2, dim=1)
        target_norm = torch.linalg.vector_norm(target_features, ord=2, dim=1)
        p = self.soft_histogram(source_norm).clamp_min(1e-8)
        q = self.soft_histogram(target_norm).clamp_min(1e-8)
        return torch.sum(p * torch.log(p / q)) + torch.sum(q * torch.log(q / p))


def normalize_x(x, mean, std):
    return (x - mean) / std


def evaluate(model, loader, device, x_stats, y_stats):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = normalize_x(xb.to(device), *x_stats)
            pred, _, _ = model(xb, alpha=0.0)
            preds.append(pred.cpu().numpy())
            trues.append(yb.numpy())
    y_pred = np.vstack(preds).reshape(-1) * y_stats[1] + y_stats[0]
    y_true = np.vstack(trues).reshape(-1)
    return metrics(y_true, y_pred)


def train_stage1(
    model,
    hna,
    source_x,
    source_y,
    target_unlabelled_x,
    args,
    device,
    source_val_x=None,
    source_val_y=None,
):
    x_mean = torch.tensor(source_x.mean(axis=0, keepdims=True), dtype=torch.float32).unsqueeze(1).to(device)
    x_std = torch.tensor(source_x.std(axis=0, keepdims=True) + 1e-8, dtype=torch.float32).unsqueeze(1).to(device)
    y_mean = float(source_y.mean())
    y_std = float(source_y.std() + 1e-8)

    sx = normalize_x(torch.tensor(source_x, dtype=torch.float32).unsqueeze(1), x_mean.cpu(), x_std.cpu()).numpy()
    sy = ((source_y - y_mean) / y_std).astype(np.float32)
    tx = normalize_x(torch.tensor(target_unlabelled_x, dtype=torch.float32).unsqueeze(1), x_mean.cpu(), x_std.cpu()).numpy()

    source_loader = make_loader(sx[:, 0, :], sy, args.batch_size, True)
    target_loader = make_loader(tx[:, 0, :], np.zeros((len(tx), 1), dtype=np.float32), args.batch_size, True)
    val_loader = None
    if source_val_x is not None and source_val_y is not None:
        val_loader = make_loader(source_val_x, source_val_y, args.batch_size, False)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    bce = nn.BCELoss()
    best_state = None
    best_score = float("inf")
    patience = 0

    for epoch in range(args.epochs):
        model.train()
        progress = (epoch + 1) / args.epochs
        alpha = min(2.0, progress * 3.0)
        lambda_domain = min(args.domain_weight, progress * args.domain_weight * 2.0)
        gamma_progress = max(0.0, progress - 0.5) / 0.5
        gamma_hna = min(args.hna_weight, gamma_progress * args.hna_weight)
        target_iter = iter(target_loader)
        losses = []

        for xs, ys in source_loader:
            try:
                xt, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                xt, _ = next(target_iter)
            xs, ys, xt = xs.to(device), ys.to(device), xt.to(device)
            source_label = torch.ones(len(xs), 1, device=device)
            target_label = torch.zeros(len(xt), 1, device=device)
            pred_s, dom_s, feat_s = model(xs, alpha=alpha)
            _, dom_t, feat_t = model(xt, alpha=alpha)
            loss_reg = mse(pred_s, ys)
            loss_domain = 0.5 * (bce(dom_s, source_label) + bce(dom_t, target_label))
            loss_hna = hna(feat_s, feat_t)
            loss = loss_reg + lambda_domain * loss_domain + gamma_hna * loss_hna
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss_reg.detach().cpu()))

        source_train_loss = float(np.mean(losses))
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device, (x_mean, x_std), (y_mean, y_std))
            score = val_metrics["rmse"]
            status = f"source_train_loss={source_train_loss:.6f} source_val_rmse={score:.4f}"
        else:
            score = source_train_loss
            status = f"source_train_loss={score:.6f}"

        if score < best_score:
            best_score = score
            best_state = deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if (epoch + 1) % args.print_every == 0 or epoch == 0:
            print(f"stage1 epoch {epoch + 1:03d}/{args.epochs} {status}")
        if patience >= args.patience:
            print(f"stage1 early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return (x_mean, x_std), (y_mean, y_std)


def train_stage2(model, x_cal, y_cal, x_val, y_val, x_test, y_test, args, device):
    x_mean = torch.tensor(x_cal.mean(axis=0, keepdims=True), dtype=torch.float32).unsqueeze(1).to(device)
    x_std = torch.tensor(x_cal.std(axis=0, keepdims=True) + 1e-8, dtype=torch.float32).unsqueeze(1).to(device)
    y_mean = float(y_cal.mean())
    y_std = float(y_cal.std() + 1e-8)

    x_cal_norm = normalize_x(torch.tensor(x_cal, dtype=torch.float32).unsqueeze(1), x_mean.cpu(), x_std.cpu()).numpy()
    y_cal_norm = ((y_cal - y_mean) / y_std).astype(np.float32)
    train_loader = make_loader(x_cal_norm[:, 0, :], y_cal_norm, min(args.batch_size, len(x_cal)), True)
    val_loader = None
    if x_val is not None and y_val is not None:
        val_loader = make_loader(x_val, y_val, args.batch_size, False)
    test_loader = None
    if x_test is not None and y_test is not None:
        test_loader = make_loader(x_test, y_test, args.batch_size, False)

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("regressor")
    optimizer = optim.Adam(model.regressor.parameters(), lr=args.finetune_lr)
    criterion = nn.MSELoss()
    best_state = None
    best_score = float("inf")
    patience = 0

    for epoch in range(args.finetune_epochs):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred, _, _ = model(xb, alpha=0.0)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device, (x_mean, x_std), (y_mean, y_std))
            score = val_metrics["rmse"]
            status = f"target_val_rmse={score:.4f}"
        else:
            score = float(np.mean(losses))
            status = f"target_train_loss={score:.6f}"

        if score < best_score:
            best_score = score
            best_state = deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if (epoch + 1) % args.print_every == 0 or epoch == 0:
            print(f"stage2 epoch {epoch + 1:03d}/{args.finetune_epochs} {status}")
        if val_loader is not None and patience >= args.patience:
            print(f"stage2 early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    for param in model.parameters():
        param.requires_grad = True

    if test_loader is None:
        return None
    return evaluate(model, test_loader, device, (x_mean, x_std), (y_mean, y_std))


def main():
    parser = argparse.ArgumentParser(
        description="Train SAHANet for cross-domain NIR regression.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source-labelled", default="data/source_labelled.mat")
    parser.add_argument("--source-val", default=None, type=optional_path)
    parser.add_argument("--target-unlabelled", default="data/target_unlabelled.mat")
    parser.add_argument("--target-labelled", default="data/target_labelled_15.mat")
    parser.add_argument("--target-percent", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--domain-weight", type=float, default=0.3)
    parser.add_argument("--hna-weight", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--output", default="sahanet_cross_domain_results.csv")
    parser.add_argument("--model-output", default="sahanet_cross_domain.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_x, source_y = load_labelled(args.source_labelled)
    source_val_x = source_val_y = None
    if args.source_val is not None:
        source_val_x, source_val_y = load_labelled(args.source_val)
    target_unlabelled_x = load_unlabelled(args.target_unlabelled)
    x_cal, y_cal, x_val, y_val, x_test, y_test = load_target_labelled(args.target_labelled)

    model = SAHANet().to(device)
    hna = HistogramNormAlignment().to(device)
    train_stage1(
        model,
        hna,
        source_x,
        source_y,
        target_unlabelled_x,
        args,
        device,
        source_val_x,
        source_val_y,
    )
    result = train_stage2(model, x_cal, y_cal, x_val, y_val, x_test, y_test, args, device)

    row = {
        "source_labelled": str(Path(args.source_labelled)),
        "target_unlabelled": str(Path(args.target_unlabelled)),
        "target_labelled": str(Path(args.target_labelled)),
        "method": "SAHANet",
        "target_percent": args.target_percent,
        "source_labelled_samples": len(source_x),
        "target_unlabelled_spectra": len(target_unlabelled_x),
        "target_calibration_samples": len(x_cal),
        "target_validation_samples": 0 if x_val is None else len(x_val),
        "target_test_samples": 0 if x_test is None else len(x_test),
        "source_validation_samples": 0 if source_val_x is None else len(source_val_x),
        "seed": args.seed,
    }
    if result is not None:
        row.update(result)

    out = Path(args.output)
    model_out = Path(args.model_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(row)
    print(f"saved: {out.resolve()}")
    print(f"model saved: {model_out.resolve()}")


if __name__ == "__main__":
    main()
