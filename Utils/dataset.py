import logging
import os.path
import random
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torch

logger = logging.getLogger(__name__)


class WholeSlicedDataset(Dataset):
    def __init__(self, csv_file, img_root_dir, transform=None, mode='train', handle_t4='merge'):
        self.img_root_dir = img_root_dir
        self.transform = transform
        self.mode = mode

        df = pd.read_csv(csv_file)
        df = df.dropna(subset=['fname'])
        df = df[df['T-staging'] != -1]
        df['T-staging'] = pd.to_numeric(df['T-staging'], errors='coerce')

        num_t4 = len(df[df['T-staging'] == 3])
        if num_t4 > 0:
            logger.info(f"[Dataset] Found {num_t4} slices of T4 stage.")
            if handle_t4 == 'merge':
                # logger.info(" -> Merging T4 into T3 (Label 3 -> 2)")
                df.loc[df['T-staging'] == 3, 'T-staging'] = 2
            elif handle_t4 == 'drop':
                # logger.info(" -> Dropping T4 samples")
                df = df[df['T-staging'] != 3]

        self.data = df.reset_index(drop=True)
        self.patient_ids = self.data['patient-id'].values
        self.labels = self.data['T-staging'].values.astype(int)
        self.fnames = self.data['fname'].values

        unique, counts = np.unique(self.labels, return_counts=True)
        logger.info(f"[Dataset Summary] Total: {len(self.data)} | Dist: {dict(zip(unique, counts))}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.img_root_dir, self.data.iloc[idx]['fname'])
        try:
            image = Image.open(img_name).convert('RGB')
        except Exception as e:
            logger.warning(f"Error loading image {img_name}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        label = int(self.data.iloc[idx]['T-staging'])
        patient_id = str(self.data.iloc[idx]['patient-id'])

        if self.transform:
            image = self.transform(image)

        return image, label, patient_id

    def get_cls_num_list(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        count_dict = dict(zip(unique, counts))
        cls_num_list = [count_dict.get(i, 0) for i in range(3)]
        return cls_num_list


class HybridDataset(Dataset):
    def __init__(self, csv_file, img_root_dir, roi_root_dir, transform=None, mode='train', handle_t4='merge'):
        self.img_root_dir = img_root_dir
        self.roi_root_dir = roi_root_dir
        self.transform = transform
        self.mode = mode

        df = pd.read_csv(csv_file)
        df = df.dropna(subset=['fname'])

        df = df[df['T-staging'] != -1]

        df['T-staging'] = pd.to_numeric(df['T-staging'], errors='coerce')
        df = df.dropna(subset=['T-staging'])

        num_t4 = len(df[df['T-staging'] == 3])
        if num_t4 > 0:
            logger.info(f"[CRCDataset] Found {num_t4} slices of T4 stage.")
            if handle_t4 == 'merge':
                df.loc[df['T-staging'] == 3, 'T-staging'] = 2
            elif handle_t4 == 'drop':
                df = df[df['T-staging'] != 3]

        self.data = df.reset_index(drop=True)
        self.patient_ids = self.data['patient-id'].values
        self.labels = self.data['T-staging'].values.astype(int)

        logger.info("[CRCDataset] Caching ROI patch paths...")
        self.roi_cache = {}
        unique_patients = np.unique(self.patient_ids)

        for pid in unique_patients:
            pid_str_padded = str(int(pid)).zfill(3) if str(pid).isdigit() else str(pid)
            pid_str_raw = str(pid)

            possible_dirs = [
                os.path.join(self.roi_root_dir, pid_str_padded, 'lesion'),
                os.path.join(self.roi_root_dir, pid_str_raw, 'lesion')
            ]

            lesion_dir = None
            for d in possible_dirs:
                if os.path.isdir(d):
                    lesion_dir = d
                    break

            if lesion_dir:
                valid_exts = {'.jpg', '.png', '.jpeg', '.bmp'}
                patches = [
                    os.path.join(lesion_dir, f)
                    for f in os.listdir(lesion_dir)
                    if os.path.splitext(f)[1].lower() in valid_exts
                ]
                if patches:
                    self.roi_cache[str(pid)] = patches
                else:
                    self.roi_cache[str(pid)] = []
            else:
                self.roi_cache[str(pid)] = []

        unique_cls, counts = np.unique(self.labels, return_counts=True)
        logger.info(f"[CRCDataset Summary] Total: {len(self.data)} | Dist: {dict(zip(unique_cls, counts))}")

    def __len__(self):
        return len(self.data)

    def _get_random_roi(self, patient_id):
        pid_str = str(patient_id)
        candidates = self.roi_cache.get(pid_str, [])
        if not candidates:
            return None
        return random.choice(candidates)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        fname = row['fname']
        label = int(row['T-staging'])
        patient_id = row['patient-id']
        pid_str = str(patient_id)

        img_path = os.path.join(self.img_root_dir, fname)
        try:
            whole_image = Image.open(img_path).convert('RGB')
        except Exception:
            whole_image = Image.new('RGB', (448, 448), (0, 0, 0))

        roi_path = self._get_random_roi(patient_id)
        if roi_path:
            try:
                roi_image = Image.open(roi_path).convert('RGB')
            except Exception:
                roi_image = Image.new('RGB', whole_image.size, (0, 0, 0))
        else:
            roi_image = Image.new('RGB', whole_image.size, (0, 0, 0))

        if self.transform:
            whole_image = self.transform(whole_image)
            roi_image = self.transform(roi_image)

        return whole_image, roi_image, label, pid_str


class SubsetWrapper(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

        if hasattr(subset.dataset, 'labels'):
            self.labels = subset.dataset.labels[subset.indices]

    def __getitem__(self, index):
        data = self.subset[index]

        if len(data) == 3:
            img, label, pid = data
            if self.transform:
                img = self.transform(img)
            return img, label, pid

        elif len(data) == 4:
            whole, roi, label, pid = data
            if self.transform:
                whole = self.transform(whole)
                roi = self.transform(roi)
            return whole, roi, label, pid

        else:
            # Fallback
            return data

    def __len__(self):
        return len(self.subset)


def get_kfold_indices(dataset, n_splits=5, seed=2026):
    X = np.zeros(len(dataset))
    y = dataset.labels
    groups = dataset.patient_ids

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError(f"Dataset has less than 2 classes: {unique_classes}")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    folds = []
    for fold_i, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        val_y = y[val_idx]
        if len(np.unique(val_y)) < len(unique_classes):
            logger.warning(
                f"Fold {fold_i + 1} validation set is missing some classes! Labels found: {np.unique(val_y)}")

        folds.append((train_idx, val_idx))

    return folds


if __name__ == "__main__":
    "demo-1: WholeSlicedData reading process"
    "demo-2: WholeSlicedData + RoIs reading process"
    import torch
    from torchvision.transforms import transforms
    from Utils import data_preprocess

    CSV_PATH = r'D:\python\T-staging\data\T\fname2label.csv'
    IMG_DIR = r'D:\python\T-staging\data\T\image'
    ROI_DIR = r'D:\python\T-staging\data\T\tumor'

    train_transform = transforms.Compose([
        data_preprocess.AutoCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        data_preprocess.AutoCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    chs = int(input(f"choose demo [1] or demo [2]: \n"))

    if chs == 1:
        print(">>> Running Demo 1: Single Slice Mode")
        dataset = WholeSlicedDataset(
            csv_file=CSV_PATH,
            img_root_dir=IMG_DIR,
            transform=train_transform
        )
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

        print(f"Dataset Size: {len(dataset)}")

        try:
            images, labels, pids = next(iter(dataloader))

            print("\n[Batch Data Info]")
            print(f"Input Image Shape: {images.shape}")
            print(f"Label Shape:       {labels.shape}")
            print(f"Patient IDs:       {pids}")
            print(f"Sample Label:      {labels[0]}")

        except Exception as e:
            print(f"\n[Error] Demo 1 Failed: {e}")
            import traceback

            traceback.print_exc()

    elif chs == 2:
        print(">>> Running Demo 2: Hybrid Mode (Slice + ROI)")
        dataset = HybridDataset(
            csv_file=CSV_PATH,
            img_root_dir=IMG_DIR,
            roi_root_dir=ROI_DIR,
            transform=train_transform
        )
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

        print(f"Dataset Size: {len(dataset)}")

        try:
            whole_imgs, roi_imgs, labels, pids = next(iter(dataloader))

            print("\n[Batch Data Info]")
            print(f"1. Whole Slice Shape: {whole_imgs.shape}")
            print(f"2. ROI Patch Shape:   {roi_imgs.shape}")
            print(f"3. Label Shape:       {labels.shape}")
            print(f"4. Patient IDs:       {pids}")

            print("\n[DiRMA Input Preparation]")
            print("这两个 Tensor (whole_imgs, roi_imgs) 将分别被送入 DiRMA 的:")
            print(" -> Glo_Extract (ResNet50) 处理 Whole Slice")
            print(" -> Loc_Extract (MobileNet) 处理 ROI Patch")

        except Exception as e:
            print(f"\n[Error] Demo 2 Failed: {e}")
            import traceback

            traceback.print_exc()