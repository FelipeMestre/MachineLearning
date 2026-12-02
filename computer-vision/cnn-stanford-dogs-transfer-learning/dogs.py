"""Stanford Dogs with its official split: file lists, dog boxes and the dataset class."""
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import scipy.io
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_DATA = Path.home() / '.cache' / 'stanford-dogs' / 'data'


def breed_name(folder):
    """'n02085620-Chihuahua' -> 'Chihuahua'; 'n02113978-Mexican_hairless' -> 'Mexican hairless'."""
    name = folder.split('-', 1)[1].replace('_', ' ')
    return name[0].upper() + name[1:]


def load_split(data_dir, split):
    """(relative image path, label 0..119) for the official 'train' (12,000) or 'test' (8,580) list."""
    mat = scipy.io.loadmat(Path(data_dir) / f'{split}_list.mat')
    files = [str(f[0][0]) for f in mat['file_list']]
    labels = [int(label[0]) - 1 for label in mat['labels']]
    return list(zip(files, labels))


def class_names(data_dir):
    """Breed names in label order, taken from the folder each label's first image lives in."""
    names = {}
    for path, label in load_split(data_dir, 'train'):
        names.setdefault(label, breed_name(path.split('/')[0]))
    return [names[i] for i in range(len(names))]


def dog_box(data_dir, image_path):
    """Union of the annotated dog boxes of one image, as (left, top, right, bottom)."""
    root = ET.parse(Path(data_dir) / 'Annotation' / image_path[:-4]).getroot()
    boxes = [[int(b.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')] for b in root.iter('bndbox')]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def loosen(box, width, height, amount):
    """Grow a box toward the image edges: amount 0 keeps it, 1 gives the whole image."""
    left, top, right, bottom = box
    return (round(left * (1 - amount)), round(top * (1 - amount)),
            round(right + (width - right) * amount), round(bottom + (height - bottom) * amount))


class Dogs(Dataset):
    """crop: 'full' (whole photo), 'box' (the annotated dog, a little loose) or 'random' (anything in between).

    Training uses 'random' so the model works both on tight crops and on the uncropped photos a visitor uploads.
    """

    def __init__(self, data_dir, items, transform, crop='full'):
        self.data_dir, self.items, self.transform, self.crop = Path(data_dir), items, transform, crop
        self.boxes = {} if crop == 'full' else {path: dog_box(data_dir, path) for path, _ in items}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        image = Image.open(self.data_dir / 'Images' / path).convert('RGB')
        if self.crop != 'full':
            amount = 0.1 if self.crop == 'box' else random.random()
            image = image.crop(loosen(self.boxes[path], image.width, image.height, amount))
        return self.transform(image), label
