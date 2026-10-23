import torch
from torch.utils.data import Dataset
import rasterio
import numpy as np
import os
import random
from typing import List, Tuple


class SAMSegDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = 'train',
        categories: list = None,
    ):
        self.root = root
        self.split = split
        self.image_dir = os.path.join(root, split, 'images')
        self.label_dir = os.path.join(root, split, 'labels')

        self.filenames = sorted([
            f for f in os.listdir(self.image_dir)
            if f.endswith('.tif')
        ])

        if categories is None:
            categories = self._scan_categories()
        self.categories = categories
        self.category_to_idx = {cat: i for i, cat in enumerate(self.categories)}

    def _read_tif(self, path: str) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read()

    def _scan_categories(self) -> List[int]:
        all_ids = set()
        for fname in self.filenames:
            label_path = os.path.join(self.label_dir, fname)
            if os.path.exists(label_path):
                lbl = self._read_tif(label_path)
                if lbl.ndim == 3:
                    lbl = lbl[0]
                all_ids.update(np.unique(lbl).tolist())
        all_ids.discard(0)
        return sorted(all_ids)

    def __len__(self) -> int:
        if not hasattr(self, '_index'):
            full_index = self._build_index()
            # Shuffle and keep ~1/3 for this epoch
            random.shuffle(full_index)
            keep_n = max(1, len(full_index) // 3)
            self._index = full_index[:keep_n]
            self._full_len = keep_n
        return self._full_len

    def _build_index(self) -> List[Tuple[str, int]]:
        index = []
        for fname in self.filenames:
            label_path = os.path.join(self.label_dir, fname)
            if not os.path.exists(label_path):
                continue
            lbl = self._read_tif(label_path)
            if lbl.ndim == 3:
                lbl = lbl[0]
            for cls_id in self.categories:
                if (lbl == cls_id).any():
                    index.append((fname, cls_id))
        return index

    def __getitem__(self, idx):
        fname, cls_id_orig = self._index[idx]

        img_path = os.path.join(self.image_dir, fname)
        image = self._read_tif(img_path)
        image = image[:3].transpose(1, 2, 0)

        label_path = os.path.join(self.label_dir, fname)
        label = self._read_tif(label_path)
        if label.ndim == 3:
            label = label[0]

        label_mapped = np.zeros_like(label, dtype=np.int64)
        for orig_cat, idx_map in self.category_to_idx.items():
            label_mapped[label == orig_cat] = idx_map
        cls_id = self.category_to_idx[cls_id_orig]

        gt_mask = (label_mapped == cls_id)

        ys, xs = np.where(gt_mask)
        # Sample 12 random foreground points (with replacement if fewer than 12 pixels)
        n_points = 12
        n_avail = len(ys)
        if n_avail >= n_points:
            rand_indices = np.random.choice(n_avail, size=n_points, replace=False)
        else:
            rand_indices = np.random.choice(n_avail, size=n_points, replace=True)
        points_x = [xs[i].item() for i in rand_indices]
        points_y = [ys[i].item() for i in rand_indices]

        return image, points_x, points_y, gt_mask, cls_id
