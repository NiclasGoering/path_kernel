import os, csv, math, random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1) Config (these are good defaults)
# ==========================================
CONFIG = {
    "p": 97,
    "train_frac": 0.5,
    "batch_size": 1024,

    # For STE binary masks, lr needs to be relatively large.
    # This is the closest to your “working” setting.
    "lr": 0.1,
    "weight_decay": 0.05,        # applies ONLY to scores

    "epochs": 20000,
    "log_every": 100,

    "d_model": 2048,
    "n_layers": 5,

    # Scheduler: NO warm restarts (they can destroy discrete mask progress)
    "use_cosine_decay": True,
    "eta_min": 1e-3,

    # Debug: log how much scores are moving
    "log_score_stats": True,

    "seed": 42,
    "save_path": "analytics/metrics_maskonly_STE.csv",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2) STE binary mask
# ==========================================
class GetSubnetSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        return (scores > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through: pretend threshold was identity
        return grad_output


# ==========================================
# 3) Frozen weight + trainable scores (Linear)
# ==========================================
class SupermaskLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()

        # frozen base weights
        W = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(W, a=math.sqrt(5))
        self.weight = nn.Parameter(W, requires_grad=False)

        # frozen bias (IMPORTANT for deep ReLU stability)
        if bias:
            b = torch.empty(out_features)
            fan_in = in_features
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(b, -bound, bound)
            self.bias = nn.Parameter(b, requires_grad=False)
        else:
            self.bias = None

        # trainable scores
        self.scores = nn.Parameter(torch.empty_like(self.weight))
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))

    def forward(self, x):
        mask = GetSubnetSTE.apply(self.scores)
        w_eff = self.weight * mask
        return F.linear(x, w_eff, self.bias), mask


# ==========================================
# 4) Frozen embedding + trainable embedding mask
# ==========================================
class SupermaskEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()

        W = torch.empty(num_embeddings, embedding_dim)
        nn.init.normal_(W, mean=0.0, std=1.0 / math.sqrt(embedding_dim))
        self.weight = nn.Parameter(W, requires_grad=False)

        self.scores = nn.Parameter(torch.empty_like(self.weight))
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))

    def forward(self, x):
        # x: [B, 2] ints
        mask = GetSubnetSTE.apply(self.scores)          # [p, d]
        w_eff = self.weight * mask
        emb = F.embedding(x, w_eff)                     # [B, 2, d]
        return emb, mask


# ==========================================
# 5) Model
# ==========================================
class GrokkingFFNNMaskOnly(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p, d, L = cfg["p"], cfg["d_model"], cfg["n_layers"]

        self.embedding = SupermaskEmbedding(p, d)

        layers = []
        layers.append(SupermaskLinear(2 * d, d, bias=True))
        for _ in range(L - 1):
            layers.append(SupermaskLinear(d, d, bias=True))
        layers.append(SupermaskLinear(d, p, bias=True))

        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        emb, emb_mask = self.embedding(x)               # [B,2,d]
        h = emb.reshape(emb.size(0), -1)                # [B,2d]

        masks = [emb_mask]
        for i, layer in enumerate(self.layers):
            out, m = layer(h)
            masks.append(m)
            if i < len(self.layers) - 1:
                h = F.relu(out)
            else:
                h = out
        return h, masks


# ==========================================
# 6) Data
# ==========================================
def make_data(p, train_frac, seed):
    g = torch.Generator().manual_seed(seed)
    pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))  # [p^2,2]
    targets = (pairs[:, 0] + pairs[:, 1]) % p
    perm = torch.randperm(len(pairs), generator=g)
    pairs, targets = pairs[perm], targets[perm]
    n_train = int(len(pairs) * train_frac)
    return (pairs[:n_train].long(), targets[:n_train].long(),
            pairs[n_train:].long(), targets[n_train:].long())


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    tot_loss, tot_correct, tot = 0.0, 0, 0
    mask_means = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, masks = model(x)
        loss = criterion(logits, y)

        tot_loss += float(loss.item()) * y.size(0)
        pred = logits.argmax(dim=1)
        tot_correct += int((pred == y).sum().item())
        tot += int(y.size(0))

        mask_means.append(float(sum(m.float().mean().item() for m in masks) / len(masks)))

    return tot_loss / max(1, tot), tot_correct / max(1, tot), float(np.mean(mask_means))


def get_score_params(model):
    return [p for n, p in model.named_parameters() if n.endswith(".scores")]


# ==========================================
# 7) Train
# ==========================================
def main():
    set_seed(CONFIG["seed"])
    device = CONFIG["device"]
    os.makedirs(os.path.dirname(CONFIG["save_path"]), exist_ok=True)

    train_x, train_y, test_x, test_y = make_data(CONFIG["p"], CONFIG["train_frac"], CONFIG["seed"])
    train_loader = DataLoader(TensorDataset(train_x, train_y),
                              batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y),
                             batch_size=CONFIG["batch_size"], shuffle=False)

    model = GrokkingFFNNMaskOnly(CONFIG).to(device)

    # ONLY optimize scores
    score_params = get_score_params(model)
    print("Trainable tensors (should be embedding.scores + each layer.scores):")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(" ", n, p.shape)
    print("Total trainable tensors:", len([p for p in model.parameters() if p.requires_grad]))

    optimizer = optim.AdamW(score_params, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])

    if CONFIG["use_cosine_decay"]:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=CONFIG["eta_min"]
        )
    else:
        scheduler = None

    criterion = nn.CrossEntropyLoss()

    with open(CONFIG["save_path"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc",
                    "test_loss", "test_acc", "lr", "mask_density",
                    "scores_abs_mean", "scores_abs_max"])

    for epoch in range(CONFIG["epochs"]):
        model.train()
        tot_loss, tot_correct, tot = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            tot_loss += float(loss.item()) * y.size(0)
            pred = logits.argmax(dim=1)
            tot_correct += int((pred == y).sum().item())
            tot += int(y.size(0))

        if scheduler is not None:
            scheduler.step()

        if epoch % CONFIG["log_every"] == 0:
            train_loss = tot_loss / max(1, tot)
            train_acc = tot_correct / max(1, tot)
            test_loss, test_acc, mask_density = evaluate(model, test_loader, device, criterion)
            lr = optimizer.param_groups[0]["lr"]

            # score stats (prove they’re moving)
            with torch.no_grad():
                all_scores = torch.cat([p.detach().flatten() for p in score_params])
                scores_abs_mean = float(all_scores.abs().mean().item())
                scores_abs_max = float(all_scores.abs().max().item())

            print(f"Epoch {epoch:05d} | train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                  f"lr={lr:.3e} density={mask_density:.3f} | |scores|mean={scores_abs_mean:.3f}")

            with open(CONFIG["save_path"], "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([epoch, train_loss, train_acc, test_loss, test_acc,
                            lr, mask_density, scores_abs_mean, scores_abs_max])

            if test_acc > 0.995:
                print("Grokking achieved! (test_acc > 99.5%)")
                break


if __name__ == "__main__":
    main()
