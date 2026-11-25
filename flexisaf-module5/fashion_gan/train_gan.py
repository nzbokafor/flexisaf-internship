"""
FlexiSAF Module 5: Generative AI in Practice - Fashion Design with a GAN

A conditional DCGAN (Deep Convolutional Generative Adversarial Network) learns
from 60,000 Fashion-MNIST images and then generates brand-new clothing designs
on request, e.g. "design 8 new sneakers" or "design 8 new dresses".

Creative-industry use: fashion design inspiration (generating new sketches of
garments and footwear that do not exist in the training data).

Steps:
  1. Load data   - download Fashion-MNIST and scale pixels to [-1, 1]
  2. Train GAN   - a Generator invents images, a Discriminator judges real vs fake,
                   and both improve by competing (adversarial training)
  3. Generate    - ask the trained Generator for new designs of each clothing type,
                   and save evidence (progress grids, final designs, loss curves)
"""
import gzip, urllib.request, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA, EVIDENCE = ROOT / "data", ROOT / "evidence"
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
EPOCHS, BATCH, Z = 8, 128, 64
torch.manual_seed(7)
torch.set_num_threads(max(1, torch.get_num_threads()))


# ---------- Step 1: load data ----------
def load(fname, offset):
    path = DATA / fname
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"Downloading {fname} ...")
        urllib.request.urlretrieve(URL + fname, path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8)[offset:]


# ---------- Step 2: the two networks ----------
class Generator(nn.Module):
    """Turns random noise + a clothing label into a 28x28 image."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.fc = nn.Sequential(nn.Linear(Z + 16, 128 * 7 * 7), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh(),                          # 14 -> 28
        )

    def forward(self, z, y):
        h = self.fc(torch.cat([z, self.embed(y)], 1)).view(-1, 128, 7, 7)
        return self.net(h)


class Discriminator(nn.Module):
    """Looks at an image + label and outputs how 'real' it seems."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 28 * 28)
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1), nn.LeakyReLU(0.2),                           # 28 -> 14
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),    # 14 -> 7
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, self.embed(y).view(-1, 1, 28, 28)], 1))


def grid(G, z, y, title, path):
    G.eval()
    with torch.no_grad():
        imgs = (G(z, y).squeeze(1).numpy() + 1) / 2
    G.train()
    fig, axes = plt.subplots(10, 8, figsize=(8, 10.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=1); ax.axis("off")
        if i % 8 == 0:
            ax.text(-4, 14, CLASSES[i // 8], ha="right", va="center", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.95, bottom=0.02, wspace=0.05, hspace=0.05)
    fig.savefig(path, dpi=110); plt.close(fig)


def main():
    EVIDENCE.mkdir(exist_ok=True)
    x = load("train-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28).astype(np.float32) / 127.5 - 1
    y = load("train-labels-idx1-ubyte.gz", 8).astype(np.int64)
    x, y = torch.tensor(x), torch.tensor(y)
    log = [f"Training images: {len(x)}, epochs: {EPOCHS}, noise size: {Z}"]
    print(log[-1])

    G, D = Generator(), Discriminator()
    optG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(80, Z)
    fixed_y = torch.arange(10).repeat_interleave(8)
    g_hist, d_hist = [], []
    snapshots = {1, 4, EPOCHS}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time(); perm = torch.randperm(len(x)); gl = dl = 0.0; n = 0
        for i in range(0, len(x), BATCH):
            idx = perm[i:i + BATCH]; real, lab = x[idx], y[idx]; b = len(idx)
            # Discriminator: real images -> 1 (smoothed to 0.9), fakes -> 0
            z = torch.randn(b, Z); fake = G(z, lab)
            lossD = bce(D(real, lab), torch.full((b, 1), 0.9)) + bce(D(fake.detach(), lab), torch.zeros(b, 1))
            optD.zero_grad(); lossD.backward(); optD.step()
            # Generator: try to make the Discriminator say "real"
            lossG = bce(D(fake, lab), torch.ones(b, 1))
            optG.zero_grad(); lossG.backward(); optG.step()
            gl += lossG.item(); dl += lossD.item(); n += 1
        g_hist.append(gl / n); d_hist.append(dl / n)
        log.append(f"Epoch {epoch:2d}: Generator loss {g_hist[-1]:.3f}, Discriminator loss {d_hist[-1]:.3f} ({time.time()-t0:.0f}s)")
        print(log[-1])
        if epoch in snapshots:
            grid(G, fixed_z, fixed_y, f"Generated designs after epoch {epoch}", EVIDENCE / f"designs_epoch_{epoch:02d}.png")

    # ---------- Step 3: generate brand-new designs ----------
    torch.manual_seed(2026)
    grid(G, torch.randn(80, Z), fixed_y, "New AI-generated fashion designs (8 per category)", EVIDENCE / "final_new_designs.png")

    # real examples for comparison
    fig, axes = plt.subplots(10, 8, figsize=(8, 10.5))
    for c in range(10):
        ids = torch.nonzero(y == c).squeeze()[:8]
        for j, k in enumerate(ids):
            ax = axes[c, j]; ax.imshow((x[k, 0].numpy() + 1) / 2, cmap="gray"); ax.axis("off")
            if j == 0: ax.text(-4, 14, CLASSES[c], ha="right", va="center", fontsize=8)
    fig.suptitle("Real training images (for comparison)", fontsize=11)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.95, bottom=0.02, wspace=0.05, hspace=0.05)
    fig.savefig(EVIDENCE / "real_examples.png", dpi=110); plt.close(fig)

    # loss curves
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, EPOCHS + 1), g_hist, marker="o", label="Generator")
    ax.plot(range(1, EPOCHS + 1), d_hist, marker="o", label="Discriminator")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Average loss"); ax.set_title("GAN training losses"); ax.legend()
    fig.tight_layout(); fig.savefig(EVIDENCE / "training_losses.png", dpi=110); plt.close(fig)

    (EVIDENCE / "training_output.txt").write_text("\n".join(log) + "\n")
    torch.save(G.state_dict(), ROOT / "fashion_gan" / "generator.pt")


if __name__ == "__main__":
    main()
