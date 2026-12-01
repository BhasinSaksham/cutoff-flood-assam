"""Train U-Nets with a chosen loss, exactly like step 4 (50 epochs, AdamW 3e-4, wd 1e-4, cosine LR, batch 8,
flips/rot90, mixed precision, keep best validation-IoU epoch). Only the loss differs.
Usage: python train.py bce|dice|bce_dice [seed ...]"""
import sys, os, time, gc
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

loss_name = sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]] or SEEDS
loss_fn = make_loss(loss_name)
out = EXP / "models" / loss_name; os.makedirs(out, exist_ok=True)
data = load_all()

def train_one(seed):
    path, hist_path = out / f"unet_seed{seed}.pth", out / f"history_seed{seed}.csv"
    if path.exists() and hist_path.exists():
        print(f"{loss_name} seed {seed}: already trained"); return
    seed_everything(seed)
    g = torch.Generator(); g.manual_seed(seed)
    tr = DataLoader(Chips(*data["train"], augment=True), batch_size=BATCH, shuffle=True, num_workers=0, generator=g, drop_last=True)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best, history, t0 = -1, [], time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train(); total = 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=USE_AMP):
                logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item() * len(x)
        sched.step()
        val = score(predict_probs(model, data["valid"][0]), data["valid"][1])
        history.append({"epoch": epoch, "train_loss": total / (len(tr) * BATCH), "lr": opt.param_groups[0]["lr"], **val})
        if val["IoU"] > best:
            best = val["IoU"]; torch.save(model.state_dict(), path)
        print(f"{loss_name} seed {seed} | epoch {epoch:2d} | loss {history[-1]['train_loss']:.4f} | val IoU {val['IoU']:.3f} | best {best:.3f} | {(time.time()-t0)/60:.1f} min", flush=True)
    pd.DataFrame(history).to_csv(hist_path, index=False)
    del model, opt, sched, scaler, tr; gc.collect(); torch.cuda.empty_cache()

for s in seeds:
    train_one(s)
print("TRAIN DONE", loss_name)
