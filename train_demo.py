"""Train a small Fourier Neural Operator on a 32 x 32 grid, then run it, unchanged, on 128 x 128.

    python train_demo.py                  # the demo from the video
    python train_demo.py --seed 2         # new flows and new starting weights
    python train_demo.py --from-scratch   # use the hand-written FNO in fno.py
    python train_demo.py --quick          # tiny run, only to check that everything works
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flow import coarsen, make_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--train", type=int, default=200, help="number of training flows")
ap.add_argument("--test", type=int, default=20, help="number of unseen flows")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--from-scratch", action="store_true")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.train, args.test, args.epochs = 16, 4, 5

FINE, COARSE = 128, 32
out = Path("out")
out.mkdir(exist_ok=True)
torch.manual_seed(args.seed)

# 1. Make the data with a classic solver, on the fine grid. Kept on disk, so the next run is faster.
cache = out / f"flows_seed{args.seed}_{args.train}+{args.test}.npz"
if not cache.exists():
    print("Making the flows with the classic solver (the slow part)...")
    now, later = make_pairs(args.train, FINE, first_seed=100_000 * args.seed)
    test_now, test_later = make_pairs(args.test, FINE, first_seed=100_000 * args.seed + 10_000)
    np.savez(cache, now=now, later=later, test_now=test_now, test_later=test_later)
flows = np.load(cache)

# 2. The model only ever trains on the coarse version.
x, y = coarsen(flows["now"], FINE // COARSE), coarsen(flows["later"], FINE // COARSE)
scale = float(np.abs(x).max())
tensor = lambda f: torch.tensor(f / scale, dtype=torch.float32)[:, None]
x, y = tensor(x), tensor(y)

if args.from_scratch:
    from fno import FNO
    model = FNO(channels=32, waves=12)
else:
    from neuralop.models import FNO
    # The library counts waves in both directions: 12 here means waves up to about number 6.
    model = FNO(n_modes=(12, 12), hidden_channels=32, in_channels=1, out_channels=1)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
print(f"Training on {COARSE} x {COARSE}...")
for epoch in range(args.epochs):
    order = torch.randperm(len(x))
    for i in order.split(16):
        optimizer.zero_grad()
        loss = ((model(x[i]) - y[i]) ** 2).mean() / (y[i] ** 2).mean()
        loss.backward()
        optimizer.step()
    schedule.step()
    if (epoch + 1) % 10 == 0:
        print(f"  epoch {epoch + 1}/{args.epochs}  loss {loss.item():.4f}", flush=True)


# 3. Test on flows it never saw, on the grid it knows and on finer ones it does not.
def relative_error(guess, truth):
    """Size of the mistake divided by the size of the answer, one value per flow."""
    return ((guess - truth).flatten(1).norm(dim=1) / truth.flatten(1).norm(dim=1)).numpy()


model.eval()
errors, saved = {}, {}
for n in (32, 64, 128):
    a, b = coarsen(flows["test_now"], FINE // n), coarsen(flows["test_later"], FINE // n)
    with torch.no_grad():
        guess = model(tensor(a))
    errors[n] = relative_error(guess, tensor(b))
    saved |= {f"now{n}": a, f"solver{n}": b, f"fno{n}": guess[:, 0].numpy() * scale}
    note = "the training grid" if n == COARSE else "never seen in training"
    print(f"{n:>4} x {n:<4} error {100 * errors[n].mean():.2f} %   ({note})")

name = f"{'scratch' if args.from_scratch else 'library'}_seed{args.seed}"
np.savez(out / f"{name}.npz", **saved, **{f"error{n}": e for n, e in errors.items()})
(out / f"{name}.json").write_text(json.dumps({f"error_{n}": float(e.mean()) for n, e in errors.items()}, indent=2))
if args.quick:
    print("This was only a check, so the error is meant to be huge. Run without --quick for the real result.")
print(f"Saved out/{name}.npz. Draw it with: python plot_demo.py out/{name}.npz")
