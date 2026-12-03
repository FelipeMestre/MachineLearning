"""Fine-tune a compact pretrained network on Stanford Dogs and measure it on the official test set.

    python train.py --model tiny_vit_11m_224.dist_in22k_ft_in1k --epochs 12

Model selection uses a validation set held out from train (10 photos per breed);
the 8,580 test photos are only read once, at the end.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as T

from dogs import DEFAULT_DATA, Dogs, class_names, load_split


def split_validation(items, per_class, seed):
    """Hold out `per_class` photos of every breed from the training list."""
    by_label = defaultdict(list)
    for item in items:
        by_label[item[1]].append(item)
    rng, train, valid = random.Random(seed), [], []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        valid += group[:per_class]
        train += group[per_class:]
    return train, valid


def transforms(size, mean, std):
    tensor = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    train = T.Compose([T.RandomResizedCrop(size, scale=(0.5, 1), ratio=(3 / 4, 4 / 3)), T.RandomHorizontalFlip(),
                       T.ColorJitter(0.2, 0.2, 0.2)] + tensor)
    # Evaluation is "shorter side to `size`, centre crop": the same thing the web demo does on a canvas.
    evaluate = T.Compose([T.Resize(size), T.CenterCrop(size)] + tensor)
    return train, evaluate


@torch.no_grad()
def evaluate(model, loader, device):
    """Top-1 and top-5 accuracy, plus the number of hits per class."""
    model.eval()
    top1 = top5 = total = 0
    hits = defaultdict(int)
    for images, labels in loader:
        ranked = model(images.to(device)).topk(5, dim=1).indices.cpu()
        right = ranked.eq(labels[:, None])
        top1 += right[:, 0].sum().item()
        top5 += right.any(dim=1).sum().item()
        total += len(labels)
        for label in labels[right[:, 0]].tolist():
            hits[label] += 1
    return top1 / total, top5 / total, hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, default=Path.home() / '.cache' / 'stanford-dogs' / 'runs')
    p.add_argument('--model', default='tiny_vit_11m_224.dist_in22k_ft_in1k')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=5e-4, help='learning rate of the new head; the backbone gets a tenth')
    p.add_argument('--limit', type=int, default=0, help='use only this many training photos (smoke test)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    names = class_names(args.data)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(names)).to(device)
    cfg = model.pretrained_cfg
    size = cfg['input_size'][-1]
    train_tf, eval_tf = transforms(size, cfg['mean'], cfg['std'])

    train_items, valid_items = split_validation(load_split(args.data, 'train'), per_class=10, seed=args.seed)
    test_items = load_split(args.data, 'test')
    if args.limit:
        train_items, valid_items, test_items = train_items[:args.limit], valid_items[:args.limit // 4], test_items[:args.limit // 4]

    def loader(items, tf, crop, shuffle=False):
        return DataLoader(Dogs(args.data, items, tf, crop), batch_size=args.batch, shuffle=shuffle, drop_last=shuffle,
                          num_workers=args.workers, persistent_workers=args.workers > 0)

    train_loader = loader(train_items, train_tf, 'random', shuffle=True)
    valid_loader = loader(valid_items, eval_tf, 'full')

    head = [q for n, q in model.named_parameters() if n.startswith(tuple(model.default_cfg['classifier'].split()))]
    head_ids = {id(q) for q in head}
    body = [q for q in model.parameters() if id(q) not in head_ids]
    optimizer = torch.optim.AdamW([{'params': body, 'lr': args.lr / 10}, {'params': head, 'lr': args.lr}], weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[args.lr / 10, args.lr], total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.model.split('.')[0]
    best_path, best, history = args.out / f'{tag}.pt', 0, []
    print(f'{args.model} at {size}px on {device}: {len(train_items)} train, {len(valid_items)} validation, {len(test_items)} test')
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, seen, running = time.time(), 0, 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item() * len(labels)
            seen += len(labels)
        top1, top5, _ = evaluate(model, valid_loader, device)
        history.append({'epoch': epoch, 'loss': round(running / seen, 4), 'val_top1': round(top1, 4), 'val_top5': round(top5, 4)})
        print(f'epoch {epoch:2d}  loss {running / seen:.3f}  val top-1 {top1:.1%}  top-5 {top5:.1%}  {time.time() - started:.0f}s', flush=True)
        if top1 > best:                                   # keep the best epoch, not the last one
            best = top1
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    results = {}
    for crop in ('full', 'box'):
        top1, top5, hits = evaluate(model, loader(test_items, eval_tf, crop), device)
        results[crop] = {'top1': round(top1, 4), 'top5': round(top5, 4)}
        if crop == 'full':
            counts = defaultdict(int)
            for _, label in test_items:
                counts[label] += 1
            per_class = sorted(((hits[i] / counts[i], names[i]) for i in counts), key=lambda x: x[0])
        print(f'test, {crop} photo: top-1 {top1:.2%}  top-5 {top5:.2%}')

    metrics = {
        'model': args.model, 'input_size': size, 'mean': list(cfg['mean']), 'std': list(cfg['std']),
        'parameters': sum(q.numel() for q in model.parameters()),
        'train_photos': len(train_items), 'validation_photos': len(valid_items), 'test_photos': len(test_items),
        'epochs': args.epochs, 'best_val_top1': round(best, 4), 'history': history, 'test': results,
        'hardest_breeds': [{'breed': n, 'top1': round(a, 3)} for a, n in per_class[:8]],
    }
    (args.out / f'{tag}.json').write_text(json.dumps(metrics, indent=2))
    print('saved', best_path)


if __name__ == '__main__':
    main()
