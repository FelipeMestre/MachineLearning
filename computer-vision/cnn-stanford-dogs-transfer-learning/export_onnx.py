"""Export a trained checkpoint to ONNX for the browser and check it against PyTorch.

    python export_onnx.py --model tiny_vit_5m_224.dist_in22k_ft_in1k --to ../../portfolio-redesign/assets/dogs

The exported graph takes RGB in 0..1 and returns probabilities: normalisation and softmax are
inside it, so the page only has to resize a photo and hand over its pixels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
import timm
import torch
from torch import nn
from torchvision.transforms import v2 as T

from dogs import DEFAULT_DATA, Dogs, class_names, load_split


class ForBrowser(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, pixels):
        return self.model((pixels - self.mean) / self.std).softmax(dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--runs', type=Path, default=Path.home() / '.cache' / 'stanford-dogs' / 'runs')
    p.add_argument('--model', required=True)
    p.add_argument('--to', type=Path, required=True)
    p.add_argument('--check', type=int, default=400, help='test photos to compare between PyTorch and ONNX')
    args = p.parse_args()

    tag, names = args.model.split('.')[0], class_names(args.data)
    model = timm.create_model(args.model, pretrained=False, num_classes=len(names))
    model.load_state_dict(torch.load(args.runs / f'{tag}.pt', map_location='cpu'))
    cfg = model.pretrained_cfg
    size = cfg['input_size'][-1]
    wrapped = ForBrowser(model, cfg['mean'], cfg['std']).eval()

    args.to.mkdir(parents=True, exist_ok=True)
    target = args.to / 'model.onnx'
    torch.onnx.export(wrapped, torch.rand(1, 3, size, size), target, opset_version=17, dynamo=False,
                      input_names=['pixels'], output_names=['probabilities'])

    # Same photos through both runtimes: the predictions have to agree before this ships.
    to_pixels = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToImage(), T.ToDtype(torch.float32, scale=True)])
    items = load_split(args.data, 'test')[::max(1, 8580 // args.check)][:args.check]
    session = onnxruntime.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    agree = right = 0
    worst = 0.0
    with torch.no_grad():
        for pixels, label in Dogs(args.data, items, to_pixels, 'full'):
            batch = pixels[None]
            reference = wrapped(batch).numpy()
            exported = session.run(None, {'pixels': batch.numpy()})[0]
            worst = max(worst, float(np.abs(reference - exported).max()))
            agree += int(reference.argmax() == exported.argmax())
            right += int(exported.argmax() == label)
    assert agree == len(items), f'ONNX and PyTorch disagree on {len(items) - agree} of {len(items)} photos'

    (args.to / 'breeds.json').write_text(json.dumps({'input_size': size, 'breeds': names}))
    print(f'{target} ({target.stat().st_size / 1e6:.1f} MB): same top-1 as PyTorch on {agree}/{len(items)} photos, '
          f'largest probability gap {worst:.1e}, ONNX top-1 on them {right / len(items):.1%}')


if __name__ == '__main__':
    main()
