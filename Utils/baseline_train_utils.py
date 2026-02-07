import os

import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
import numpy as np
import logging
from tqdm import tqdm
from Utils.dataset import WholeSlicedDataset, SubsetWrapper, get_kfold_indices
from Utils.metrics import generate_classification_report, log_metrics
from Utils.data_preprocess import AutoCrop
from Utils.logger import setup_logging
from Utils.callbacks import EarlyStopping
from Utils.visualization import plot_curves
from Models.Resnet import resnet
from Models.ResnetFPN import resnet_fpn
from torchvision import transforms
from losses import *

class Config:
    EXP_NAME = 'ResNet50_LogitAdj_Final'

    CSV_PATH = r'data/T/fname2label.csv'
    IMG_ROOT = 'data/T/image'
    SAVE_DIR = os.path.join('Result', EXP_NAME)

    PRETRAINED_PATH = 'pretrained/ResNet50_RadImageNet.pth'

    SEED = 2026
    NUM_FOLDS = 5

    NUM_EPOCHS = 100
    VAL_INTERVAL_STEPS = 4
    PATIENCE = 200

    BATCH_SIZE = 16
    ACCUMULATION_STEPS = 4

    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    WARMUP_EPOCHS = 5
    MAX_GRAD_NORM = 1.0

    NUM_CLASSES = 3
    IMG_SIZE = 384
    HANDLE_T4 = 'merge'

    MODEL_DEPTH = 50
    FPN_DIM = 64
    DROP_RATE = 0.5
    FREEZE_BACKBONE = True

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4

class BaselineKFoldTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.logger = logging.getLogger(__name__)

        self.train_transform = transforms.Compose([
            AutoCrop(size=cfg.IMG_SIZE, threshold=30, pad=0),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.val_transform = transforms.Compose([
            AutoCrop(size=cfg.IMG_SIZE, threshold=30, pad=0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.logger.info(f"Initializing Dataset...")
        self.dataset = WholeSlicedDataset(
            csv_file=cfg.CSV_PATH, img_root_dir=cfg.IMG_ROOT,
            transform=None, handle_t4=cfg.HANDLE_T4
        )

    def _get_model(self):
        self.logger.info(f"Building Model: ResNet{self.cfg.MODEL_DEPTH}")

        if 'FPN' in self.cfg.EXP_NAME:
            model = resnet_fpn(depth=self.cfg.MODEL_DEPTH, num_classes=self.cfg.NUM_CLASSES,
                               fpn_channels=self.cfg.FPN_DIM, pretrained=False,
                               freeze_backbone=self.cfg.FREEZE_BACKBONE, dropout=self.cfg.DROP_RATE)
        else:
            model = resnet(depth=self.cfg.MODEL_DEPTH, num_classes=self.cfg.NUM_CLASSES,
                           pretrained=False, freeze_backbone=self.cfg.FREEZE_BACKBONE, dropout=self.cfg.DROP_RATE)

        if self.cfg.PRETRAINED_PATH and os.path.exists(self.cfg.PRETRAINED_PATH):
            self.logger.info(f"Loading weights from {self.cfg.PRETRAINED_PATH} ...")
            checkpoint = torch.load(self.cfg.PRETRAINED_PATH)

            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            keys_to_remove = [k for k in state_dict.keys() if 'fc' in k or 'classifier' in k]
            for k in keys_to_remove:
                del state_dict[k]

            msg = model.load_state_dict(state_dict, strict=False)
            self.logger.info(f"Weights loaded. Missing keys (Expected for FC): {msg.missing_keys}")
        else:
            self.logger.info("Custom weights not found. Falling back to ImageNet (torchvision).")
            if 'FPN' not in self.cfg.EXP_NAME:
                model = resnet(depth=self.cfg.MODEL_DEPTH, num_classes=self.cfg.NUM_CLASSES,
                               pretrained=True, freeze_backbone=self.cfg.FREEZE_BACKBONE, dropout=self.cfg.DROP_RATE)

        return model

    def validate(self, model, loader, criterion, step_num):
        model.eval()
        running_loss = 0.0
        all_logits, all_labels, all_pids = [], [], []

        with torch.no_grad():
            for imgs, labels, pids in loader:
                imgs, labels = imgs.to(self.cfg.DEVICE), labels.to(self.cfg.DEVICE)
                logits = model(imgs)
                loss = criterion(logits, labels)
                running_loss += loss.item()
                all_logits.append(logits)
                all_labels.append(labels)
                all_pids.extend(pids)

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)

        report = generate_classification_report(all_logits, all_labels, all_pids, num_classes=self.cfg.NUM_CLASSES)
        log_metrics(self.logger, report, step_num, stage=f'Val [Step {step_num}]')

        return running_loss / len(loader), report

    def run(self):
        folds = get_kfold_indices(self.dataset, n_splits=self.cfg.NUM_FOLDS, seed=self.cfg.SEED)

        kfold_metrics = {'acc': [], 'auc': [], 'f1': [], 't2_rec': []}

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            fold_num = fold_idx + 1
            self.logger.info(f"\n{'#' * 20} Fold {fold_num}/{self.cfg.NUM_FOLDS} {'#' * 20}")

            history = {
                'steps': [],
                'train_loss': [], 'val_loss': [],
                'val_acc': [], 'val_prec': [], 'val_rec': [], 'val_f1': [], 'val_t2_rec': []
            }

            train_labels = self.dataset.labels[train_idx]
            fold_cls_counts = np.bincount(train_labels, minlength=self.cfg.NUM_CLASSES)
            self.logger.info(f"Fold {fold_num} Class Counts: {fold_cls_counts}")

            train_loader = DataLoader(
                SubsetWrapper(Subset(self.dataset, train_idx), self.train_transform),
                batch_size=self.cfg.BATCH_SIZE,
                shuffle=True,
                num_workers=self.cfg.NUM_WORKERS
            )
            val_loader = DataLoader(
                SubsetWrapper(Subset(self.dataset, val_idx), self.val_transform),
                batch_size=self.cfg.BATCH_SIZE, shuffle=False, num_workers=self.cfg.NUM_WORKERS
            )

            self.cfg.FREEZE_BACKBONE = True
            model = self._get_model().to(self.cfg.DEVICE)

            optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=self.cfg.LEARNING_RATE, momentum=0.9, weight_decay=self.cfg.WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=self.cfg.NUM_EPOCHS)

            train_criterion = LogitAdjustmentLoss(fold_cls_counts, tau=1.2).to(self.cfg.DEVICE)

            val_criterion = nn.CrossEntropyLoss().to(self.cfg.DEVICE)

            best_model_path = os.path.join(self.cfg.SAVE_DIR, f'fold_{fold_num}_best.pt')
            early_stopping = EarlyStopping(
                patience=self.cfg.PATIENCE, verbose=True, path=best_model_path, logger=self.logger
            )

            global_step = 0
            best_acc = 0.0
            accum_loss = 0.0

            for epoch in range(1, self.cfg.NUM_EPOCHS + 1):
                if epoch == 6:
                    self.logger.info(">>> Unfreezing Backbone! Using Layer-wise LR <<<")
                    for param in model.parameters(): param.requires_grad = True

                    backbone_params = []
                    head_params = []
                    for name, param in model.named_parameters():
                        if 'fc' in name or 'head' in name: head_params.append(param)
                        else: backbone_params.append(param)

                    optimizer = optim.SGD([
                        {'params': backbone_params, 'lr': 1e-5},
                        {'params': head_params, 'lr': 1e-3}
                    ], momentum=0.9, weight_decay=self.cfg.WEIGHT_DECAY)

                    scheduler = CosineAnnealingLR(optimizer, T_max=self.cfg.NUM_EPOCHS - 5)

                model.train()
                pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

                for batch_idx, (imgs, labels, _) in enumerate(pbar):
                    imgs, labels = imgs.to(self.cfg.DEVICE), labels.to(self.cfg.DEVICE)

                    logits = model(imgs)
                    loss = train_criterion(logits, labels)

                    loss = loss / self.cfg.ACCUMULATION_STEPS
                    loss.backward()
                    accum_loss += loss.item() * self.cfg.ACCUMULATION_STEPS

                    if (batch_idx + 1) % self.cfg.ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.cfg.MAX_GRAD_NORM)
                        optimizer.step()
                        optimizer.zero_grad()

                        global_step += 1

                        if global_step % self.cfg.VAL_INTERVAL_STEPS == 0:
                            avg_train_loss = accum_loss / self.cfg.VAL_INTERVAL_STEPS
                            accum_loss = 0.0

                            val_loss, report = self.validate(model, val_loader, val_criterion, global_step)
                            model.train()

                            history['steps'].append(global_step)
                            history['train_loss'].append(avg_train_loss)
                            history['val_loss'].append(val_loss)
                            history['val_acc'].append(report['patient']['acc'])
                            history['val_prec'].append(report['patient']['p'].float().mean().item())
                            history['val_rec'].append(report['patient']['r'].float().mean().item())
                            history['val_f1'].append(report['patient']['f1'].float().mean().item())
                            history['val_t2_rec'].append(report['patient']['r'][1].item())

                            plot_curves(history, self.cfg.SAVE_DIR, fold_num)

                            if report['patient']['acc'] > best_acc:
                                best_acc = report['patient']['acc']
                                self.logger.info(f">>> Best Patient Acc Updated: {best_acc:.4f} (Step {global_step})")

                            early_stopping(val_loss, model)
                            if early_stopping.early_stop:
                                self.logger.info(f"Early stopping triggered at Step {global_step}")
                                break

                    pbar.set_postfix({'loss': f"{loss.item() * self.cfg.ACCUMULATION_STEPS:.4f}"})

                scheduler.step()
                if early_stopping.early_stop: break

            self.logger.info(f">>> Reloading Best Model (Fold {fold_num}) <<<")
            if os.path.exists(best_model_path):
                model.load_state_dict(torch.load(best_model_path))
                _, final_report = self.validate(model, val_loader, val_criterion, global_step)

                kfold_metrics['acc'].append(final_report['patient']['acc'])
                kfold_metrics['auc'].append(final_report['patient']['auc'])
                kfold_metrics['f1'].append(np.mean(final_report['patient']['f1'].float().numpy()))
                kfold_metrics['t2_rec'].append(final_report['patient']['r'][1].item())

                plot_curves(history, self.cfg.SAVE_DIR, fold_num)
            else:
                self.logger.error("Best model path not found, skipping reload.")

        self.logger.info("="*30 + " Final Cross-Validation Summary " + "="*30)
        self.logger.info(f"Avg Acc:    {np.mean(kfold_metrics['acc']):.4f} ± {np.std(kfold_metrics['acc']):.4f}")
        self.logger.info(f"Avg AUC:    {np.mean(kfold_metrics['auc']):.4f} ± {np.std(kfold_metrics['auc']):.4f}")
        self.logger.info(f"Avg F1:     {np.mean(kfold_metrics['f1']):.4f} ± {np.std(kfold_metrics['f1']):.4f}")
        self.logger.info(f"Avg T2 Rec: {np.mean(kfold_metrics['t2_rec']):.4f} ± {np.std(kfold_metrics['t2_rec']):.4f}")

def main():
    cfg = Config()
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    setup_logging(cfg.SAVE_DIR)
    trainer = BaselineKFoldTrainer(cfg)
    trainer.run()

if __name__ == '__main__':
    main()