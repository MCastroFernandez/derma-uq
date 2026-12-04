"""Dataset, transforms and dataloaders.

Expected folder layout under ``data_path``::

    data_path/
        train/<class_name>/*.png|jpg
        val/<class_name>/...
        test/<class_name>/...
"""

import os

import numpy as np
import torch
import torchvision.transforms.v2 as v2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torchvision import transforms as T

from uqderma.utils import set_seed

IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
INCEPTION_NORM = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # scales inputs to [-1, 1]


def get_norm(architecture: str):
    """Normalisation (mean, std) used for each backbone."""
    if architecture.lower() == "inceptionv3":
        return INCEPTION_NORM
    return IMAGENET_NORM


class WorkerInitializer:
    def __init__(self, seed: int):
        self.seed = seed

    def __call__(self, worker_id: int):
        set_seed(self.seed + worker_id)


def get_transforms(model_input_image_shape, norm=None):
    if norm is not None and len(norm) == 0:
        norm = None
    if norm is not None and len(norm) != 2:
        raise ValueError("norm must be a (mean, std) pair")

    if isinstance(model_input_image_shape, (tuple, list)):
        image_size = min(model_input_image_shape)
    else:
        image_size = model_input_image_shape

    train_augment = v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(degrees=11.46),
        v2.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        v2.RandomResizedCrop(size=image_size, scale=(0.9, 1.0)),
        v2.ColorJitter(contrast=0.2),
    ])

    # TTA is applied to already normalised tensors, so only spatial flips are used.
    tta = v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
    ])

    trf_train = [T.Resize(image_size), T.CenterCrop(image_size), train_augment, T.ToTensor()]
    trf_eval = [T.Resize(image_size), T.CenterCrop(image_size), T.ToTensor()]

    if norm is not None:
        mu, std = norm
        trf_train.append(T.Normalize(mu, std))
        trf_eval.append(T.Normalize(mu, std))

    return {
        "train": T.Compose(trf_train),
        "val": T.Compose(trf_eval),
        "test": T.Compose(trf_eval),
        "tta": tta,
    }


class Derma(Dataset):
    """Image-folder dataset that also returns the file stem (used to join with expert labels)."""

    def __init__(self, root_dir: str, labels: dict, transform=None, num_samples=None) -> None:
        super().__init__()
        self.x, self.y = [], []
        for label in np.unique([str(k) for k in labels.keys()]):
            file_names = sorted(os.listdir(os.path.join(root_dir, label)))
            if num_samples is not None:
                file_names = file_names[:num_samples]
            self.x.extend(os.path.join(root_dir, label, name) for name in file_names)
            self.y.extend([labels[label]] * len(file_names))
        self.transform = transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img_path = self.x[idx]
        x = Image.open(img_path).convert("RGB")
        if self.transform:
            x = self.transform(x)
        fname = os.path.splitext(os.path.basename(img_path))[0]
        return x, self.y[idx], fname


def get_dataloader(model_input_image_shape, input_path=None, labels=None, norm=None,
                   batch_size=16, random_seed=1, validation=False):
    """Return ``(train, test)`` loaders, or ``(train, test, val)`` if ``validation=True``."""
    if input_path is None:
        input_path = os.getcwd()

    set_seed(random_seed)
    tfs = get_transforms(model_input_image_shape, norm)

    # The training loader is only used by SWAG/SGLD sampling (full training set).
    data_train = Derma(os.path.join(input_path, "train"), labels=labels, transform=tfs["train"])
    data_test = Derma(os.path.join(input_path, "test"), labels=labels, transform=tfs["test"])

    generator = torch.Generator().manual_seed(random_seed)
    worker_init = WorkerInitializer(seed=random_seed)
    loader_kwargs = dict(batch_size=batch_size, num_workers=0, pin_memory=False,
                         worker_init_fn=worker_init, generator=generator)

    train_loader = DataLoader(
        data_train,
        sampler=RandomSampler(data_train, generator=generator, replacement=True),
        **loader_kwargs,
    )
    test_loader = DataLoader(data_test, sampler=SequentialSampler(data_test), **loader_kwargs)

    if validation:
        data_val = Derma(os.path.join(input_path, "val"), labels=labels, transform=tfs["val"])
        val_loader = DataLoader(data_val, sampler=SequentialSampler(data_val), **loader_kwargs)
        return train_loader, test_loader, val_loader

    return train_loader, test_loader
