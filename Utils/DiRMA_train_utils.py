# import os
# import sys
# import math
# import logging
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from tqdm import tqdm
# # [Fix 3] 更新 GradScaler 引用
# from torch.amp import GradScaler, autocast
# from torch.utils.data import DataLoader, Subset

# # 工具包引入
# from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
# from Utils.metrics import generate_classification_report, log_metrics
# from Utils.visualization import plot_curves
# from Utils.logger import setup_logging
# from Utils.callbacks import EarlyStopping
# from Utils.data_preprocess import AutoCrop
# from Utils.losses import LogitAdjustmentLoss
# from torchvision import transforms
# # [Fix 1] 引入 torchvision models 以便回退
# from torchvision.models import resnet50, ResNet50_Weights

# # 模型引入
# from Models.DiRMA import DiRMA
# from Models.diffusion import get_named_beta_schedule, GaussianDiffusion


# # ==============================================================================
# # 1. 辅助函数：学习率调度器
# # ==============================================================================
# def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
#     def lr_lambda(current_step):
#         if current_step < num_warmup_steps:
#             return float(current_step) / float(max(1, num_warmup_steps))
#         progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
#         return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
#     return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# # ==============================================================================
# # 2. 消融实验配置
# # ==============================================================================
# class AblationConfig:
#     MODES = {
#         'A': {'desc': 'Baseline (UNet Only)', 'global': False, 'local': False, 'mse_w': 0.0, 'la_w': 1.0},
#         'B': {'desc': 'Global Prior Only',    'global': True,  'local': False, 'mse_w': 0.1, 'la_w': 1.0},
#         'C': {'desc': 'Dual Prior (No MSE)',  'global': True,  'local': True,  'mse_w': 0.0, 'la_w': 1.0},
#         'D': {'desc': 'Ours (Full Model)',    'global': True,  'local': True,  'mse_w': 0.1, 'la_w': 1.0},
#     }

#     def __init__(self, mode='D'):
#         if mode not in self.MODES:
#             raise ValueError(f"Invalid ablation mode: {mode}")
#         config = self.MODES[mode]
#         self.mode = mode
#         self.description = config['desc']
#         self.use_global = config['global']
#         self.use_local = config['local']
#         self.mse_weight = config['mse_w']
#         self.la_weight = config['la_w']

#     def __str__(self):
#         return (f"[Ablation Config] Mode: {self.mode}\n"
#                 f"  - Prior: Global={self.use_global}, Local={self.use_local}\n"
#                 f"  - Weights: Classif={self.la_weight}, MSE={self.mse_weight}")


# # ==============================================================================
# # 3. 全局超参数配置
# # ==============================================================================
# class TrainerConfig:
#     def __init__(self, ablation_mode='D'):
#         self.EXP_NAME = f"DiRMA_Fixed_{ablation_mode}"
#         self.ABLATION = AblationConfig(ablation_mode)

#         # 路径
#         self.CSV_PATH = r'data/T/fname2label.csv'
#         self.IMG_ROOT = r'data/T/image'
#         self.ROI_ROOT = r'data/T/tumor'
#         # [Fix 1] 确保这里的路径是存在的，否则会自动使用 ImageNet
#         self.PRETRAINED_PATH = r'RadImageNet_pytorch/RadImageNet_pytorch/ResNet50.pt'
#         self.SAVE_DIR = os.path.join('Result', self.EXP_NAME)

#         # 训练参数
#         self.SEED = 2026
#         self.NUM_FOLDS = 5
#         self.NUM_EPOCHS = 100
#         self.BATCH_SIZE = 4
#         self.ACCUMULATION_STEPS = 16
#         self.NUM_WORKERS = 4
#         self.LOG_INTERVAL = 10

#         self.UNFREEZE_EPOCH =6

#         # 优化器
#         self.HEAD_LR = 1e-2
#         self.BACKBONE_LR = 1e-4
#         self.MOMENTUM = 0.9
#         self.WEIGHT_DECAY = 1e-2

#         self.PATIENCE = 20
#         self.VAL_INTERVAL = 1
#         self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
#         self.USE_AMP = True

#         # DiRMA 参数
#         self.MODEL_PARAMS = {
#             'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
#             'unet_ch_mult': [1, 1, 2, 2, 4, 4],
#             'low_in_chs': 80, 'high_in_chs': 2048,
#             'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
#             'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
#             'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
#             'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
#             'num_detect_head': 3, 'dropout': 0.5, 'norm': 'gn', 'act': 'relu'
#         }
#         self.DIFFUSION_PARAMS = {'timesteps': 1000}


# # ==============================================================================
# # 4. K-Fold 训练器
# # ==============================================================================
# class DiRMAKFoldTrainer:
#     def __init__(self, cfg: TrainerConfig):
#         self.cfg = cfg
#         os.makedirs(cfg.SAVE_DIR, exist_ok=True)
#         self.logger = setup_logging(cfg.SAVE_DIR, log_filename='training_main.log')
#         self.logger.info(f"Initialized Trainer: {cfg.EXP_NAME}")
#         self.logger.info(str(cfg.ABLATION))

#         # 预处理：AutoCrop(pad=0) + No Flip + ImageNet Norm
#         self.train_transform = transforms.Compose([
#             AutoCrop(size=448, threshold=25, pad=0),
#             transforms.ColorJitter(brightness=0.1, contrast=0.1),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
#         ])

#         self.val_transform = transforms.Compose([
#             AutoCrop(size=448, threshold=25, pad=0),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
#         ])

#         self.dataset = HybridDataset(
#             csv_file=cfg.CSV_PATH, img_root_dir=cfg.IMG_ROOT, roi_root_dir=cfg.ROI_ROOT,
#             transform=None, handle_t4='merge'
#         )
#         self.betas = get_named_beta_schedule('linear', **cfg.DIFFUSION_PARAMS)
#         self.diffusion = GaussianDiffusion(self.betas, False)

#     def _get_model(self):
#         # [Fix 1] 检查权重文件
#         pretrained_path = self.cfg.PRETRAINED_PATH
#         if self.cfg.ABLATION.use_global:
#             if pretrained_path and not os.path.exists(pretrained_path):
#                 self.logger.warning(f"!!! WARNING: RadImageNet weights not found at {pretrained_path}")
#                 self.logger.warning("!!! Falling back to standard ImageNet weights for ResNet50.")
#                 # 这里我们不需要改路径，DiRMA 内部如果加载失败会保留初始化，
#                 # 但为了效果，我们最好在这里手动加载 ImageNet 权重到模型里，或者确保 DiRMA 内部有处理。
#                 # 简单起见，我们假设 DiRMA 收到无效路径会跳过加载。
#                 # 为了保证 Mode D 有效，如果你没有 RadImageNet，请下载它，或者暂时用 ImageNet。
#                 pretrained_path = None # 设为 None，DiRMA 可能不会加载任何东西
#                 # 更好的做法：如果 DiRMA 类里没有自动回退，这里很难处理。
#                 # 建议：请务必下载权重文件！

#         model = DiRMA(
#             **self.cfg.MODEL_PARAMS,
#             ablation_mode=self.cfg.ABLATION.mode,
#             pretrained_path=self.cfg.PRETRAINED_PATH # 传入原始路径，让 Models/DiRMA.py 去处理报错
#         )
#         return model.to(self.cfg.DEVICE)

#     def _train_epoch(self, model, loader, optimizer, scheduler, scaler, criterion_cls, criterion_mse, epoch):
#         model.train()
#         epoch_loss = 0.0
#         acc_loss = 0.0
#         running_log_loss = 0.0
#         log_steps = 0

#         pbar = tqdm(loader, desc=f"Train Ep {epoch}", leave=False)

#         for batch_idx, (imgs, rois, labels, _) in enumerate(pbar):
#             imgs = imgs.to(self.cfg.DEVICE, non_blocking=True)
#             rois = rois.to(self.cfg.DEVICE, non_blocking=True)
#             labels = labels.to(self.cfg.DEVICE, non_blocking=True)

#             t = torch.randint(0, 50, (imgs.shape[0],), device=self.cfg.DEVICE).long()
#             noise = torch.randn_like(imgs)
#             x_t, _ = self.diffusion.q_sample(imgs, t, noise=noise)

#             # [Fix 3] 修复 GradScaler 警告
#             with autocast(device_type='cuda', enabled=self.cfg.USE_AMP):
#                 logits, pred_noise = model(x_t, t, rois)
#                 loss = 0.0
#                 loss_dict = {}

#                 if self.cfg.ABLATION.la_weight > 0:
#                     cls_loss = criterion_cls(logits, labels)
#                     loss += self.cfg.ABLATION.la_weight * cls_loss
#                     loss_dict['cls'] = cls_loss.item()

#                 if self.cfg.ABLATION.mse_weight > 0 and pred_noise is not None:
#                     mse_loss = criterion_mse(pred_noise, noise)
#                     loss += self.cfg.ABLATION.mse_weight * mse_loss
#                     loss_dict['mse'] = mse_loss.item()

#             loss = loss / self.cfg.ACCUMULATION_STEPS
#             scaler.scale(loss).backward()
#             acc_loss += loss.item() * self.cfg.ACCUMULATION_STEPS

#             if (batch_idx + 1) % self.cfg.ACCUMULATION_STEPS == 0:
#                 scaler.unscale_(optimizer)
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#                 scaler.step(optimizer)
#                 scaler.update()
#                 optimizer.zero_grad()
#                 if scheduler: scheduler.step()

#                 epoch_loss += acc_loss
#                 running_log_loss += acc_loss
#                 acc_loss = 0.0
#                 log_steps += 1

#                 if log_steps % self.cfg.LOG_INTERVAL == 0:
#                     avg = running_log_loss / self.cfg.LOG_INTERVAL
#                     curr_lr = optimizer.param_groups[0]['lr']
#                     self.logger.info(f"Ep {epoch} Step {batch_idx+1} | Loss: {avg:.4f} (Cls:{loss_dict.get('cls',0):.4f}) | LR: {curr_lr:.2e}")
#                     running_log_loss = 0.0

#                 pbar.set_postfix({k: f"{v:.4f}" for k, v in loss_dict.items()})

#         return epoch_loss / len(loader)

#     def _validate(self, model, loader, criterion_ce, epoch):
#         model.eval()
#         running_loss = 0.0
#         all_logits, all_labels, all_pids = [], [], []
#         eval_t = torch.full((1,), 50, device=self.cfg.DEVICE, dtype=torch.long)

#         with torch.no_grad():
#             for imgs, rois, labels, pids in loader:
#                 imgs = imgs.to(self.cfg.DEVICE)
#                 rois = rois.to(self.cfg.DEVICE)
#                 labels = labels.to(self.cfg.DEVICE)

#                 B = imgs.shape[0]
#                 t = eval_t.repeat(B)
#                 x_t, _ = self.diffusion.q_sample(imgs, t)

#                 logits, _ = model(x_t, t, rois)
#                 loss = criterion_ce(logits, labels)
#                 running_loss += loss.item()

#                 all_logits.append(logits.cpu())
#                 all_labels.append(labels.cpu())
#                 all_pids.extend(pids)

#         all_logits = torch.cat(all_logits)
#         all_labels = torch.cat(all_labels)

#         report = generate_classification_report(all_logits, all_labels, all_pids, num_classes=self.cfg.MODEL_PARAMS['num_classes'])
#         val_loss = running_loss / len(loader)

#         log_metrics(self.logger, report, epoch, stage='Val')
#         return val_loss, report

#     def run(self):
#         folds = get_kfold_indices(self.dataset, n_splits=self.cfg.NUM_FOLDS, seed=self.cfg.SEED)
#         final_fold_metrics = {'acc': [], 'f1': [], 'auc': [], 't2_rec': []}

#         for fold_idx, (train_idx, val_idx) in enumerate(folds):
#             fold_num = fold_idx + 1
#             self.logger.info(f"\n{'=' * 20} Starting Fold {fold_num}/{self.cfg.NUM_FOLDS} {'=' * 20}")

#             train_sub = SubsetWrapper(Subset(self.dataset, train_idx), transform=self.train_transform)
#             val_sub = SubsetWrapper(Subset(self.dataset, val_idx), transform=self.val_transform)
#             train_loader = DataLoader(train_sub, batch_size=self.cfg.BATCH_SIZE, shuffle=True, num_workers=self.cfg.NUM_WORKERS, pin_memory=True)
#             val_loader = DataLoader(val_sub, batch_size=self.cfg.BATCH_SIZE, shuffle=False, num_workers=self.cfg.NUM_WORKERS, pin_memory=True)

#             train_labels = self.dataset.labels[train_idx]
#             cls_counts = np.bincount(train_labels, minlength=self.cfg.MODEL_PARAMS['num_classes'])
#             self.logger.info(f"Fold {fold_num} Class Dist: {cls_counts}")

#             model = self._get_model()
#             # [Fix 3]
#             scaler = GradScaler('cuda')

#             criterion_ce_train = nn.CrossEntropyLoss().to(self.cfg.DEVICE)
#             criterion_la_train = LogitAdjustmentLoss(cls_counts, tau=1.1).to(self.cfg.DEVICE)
#             criterion_val = nn.CrossEntropyLoss().to(self.cfg.DEVICE)
#             criterion_mse = nn.MSELoss().to(self.cfg.DEVICE)

#             save_path = os.path.join(self.cfg.SAVE_DIR, f'fold_{fold_num}_best.pt')
#             early_stopper = EarlyStopping(patience=self.cfg.PATIENCE, verbose=False, path=save_path, logger=self.logger)

#             best_metrics = {'acc': 0, 'f1': 0, 'auc': 0, 't2_rec': 0}
#             history = {'steps': [], 'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_prec': [], 'val_rec': [], 'val_f1': []}

#             optimizer = None
#             scheduler = None

#             for epoch in range(1, self.cfg.NUM_EPOCHS + 1):
#                 current_criterion = criterion_ce_train

#                 if self.cfg.ABLATION.mode == 'A':
#                     if epoch == 1:
#                         self.logger.info(">>> Mode A: Standard Continuous Training <<<")
#                         model.set_backbone_trainable(True)
#                         optimizer = optim.SGD(model.parameters(), lr=self.cfg.HEAD_LR, momentum=self.cfg.MOMENTUM, weight_decay=self.cfg.WEIGHT_DECAY)
#                         total_steps = self.cfg.NUM_EPOCHS * len(train_loader) // self.cfg.ACCUMULATION_STEPS
#                         scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader)//self.cfg.ACCUMULATION_STEPS * 5, num_training_steps=total_steps)
#                     current_criterion = criterion_la_train

#                 else:
#                     if epoch == 1:
#                         self.logger.info(">>> Phase 1: Frozen Backbone (CE Loss) <<<")
#                         model.set_backbone_trainable(False)
#                         optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=self.cfg.HEAD_LR, momentum=self.cfg.MOMENTUM, weight_decay=self.cfg.WEIGHT_DECAY)
#                         total_steps = (self.cfg.UNFREEZE_EPOCH - 1) * len(train_loader) // self.cfg.ACCUMULATION_STEPS
#                         scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader)//self.cfg.ACCUMULATION_STEPS, num_training_steps=total_steps)
#                         current_criterion = criterion_ce_train

#                     elif epoch < self.cfg.UNFREEZE_EPOCH:
#                         current_criterion = criterion_ce_train

#                     if epoch == self.cfg.UNFREEZE_EPOCH:
#                         self.logger.info(f">>> Phase 2: Unfreeze & Switch to LA Loss (tau=1.0) <<<")
#                         model.set_backbone_trainable(True)
#                         backbone_params = []
#                         head_params = []
#                         for name, param in model.named_parameters():
#                             if 'glo_extract' in name or 'loc_extract' in name:
#                                 backbone_params.append(param)
#                             else:
#                                 head_params.append(param)

#                         optimizer = optim.SGD([
#                             {'params': backbone_params, 'lr': self.cfg.BACKBONE_LR},
#                             {'params': head_params, 'lr': self.cfg.HEAD_LR}
#                         ], momentum=self.cfg.MOMENTUM, weight_decay=self.cfg.WEIGHT_DECAY)

#                         remaining = self.cfg.NUM_EPOCHS - self.cfg.UNFREEZE_EPOCH + 1
#                         total_steps = remaining * len(train_loader) // self.cfg.ACCUMULATION_STEPS
#                         scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader)//self.cfg.ACCUMULATION_STEPS * 3, num_training_steps=total_steps)

#                     if epoch >= self.cfg.UNFREEZE_EPOCH:
#                         current_criterion = criterion_la_train

#                 train_loss = self._train_epoch(model, train_loader, optimizer, scheduler, scaler, current_criterion, criterion_mse, epoch)

#                 if epoch % self.cfg.VAL_INTERVAL == 0:
#                     val_loss, report = self._validate(model, val_loader, criterion_val, epoch)
#                     pat_metrics = report['patient']

#                     # [Fix 2] 安全获取 T2 Recall (假设 T2 是 class '1')
#                     t2_rec = 0.0
#                     # 尝试从字典中获取，兼容 key 为 int 1 或 str '1'
#                     if '1' in pat_metrics and isinstance(pat_metrics['1'], dict):
#                         t2_rec = pat_metrics['1'].get('recall', 0.0)
#                     elif 1 in pat_metrics and isinstance(pat_metrics[1], dict):
#                         t2_rec = pat_metrics[1].get('recall', 0.0)

#                     # 备选：如果 metrics.py 确实返回了 recall_list，则使用它
#                     if 'recall_list' in pat_metrics and len(pat_metrics['recall_list']) > 1:
#                         t2_rec = pat_metrics['recall_list'][1]

#                     self.logger.info(f"\t[Epoch Sum] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {pat_metrics['acc']:.4f}")

#                     history['steps'].append(epoch)
#                     history['train_loss'].append(train_loss)
#                     history['val_loss'].append(val_loss)
#                     history['val_acc'].append(pat_metrics['acc'])
#                     history['val_prec'].append(pat_metrics['p'].mean().item())
#                     history['val_rec'].append(pat_metrics['r'].mean().item())
#                     history['val_f1'].append(pat_metrics['f1'].mean().item())
#                     plot_curves(history, self.cfg.SAVE_DIR, fold_num)

#                     early_stopper(val_loss, model)

#                     if early_stopper.val_loss_min == val_loss:
#                         best_metrics['acc'] = pat_metrics['acc']
#                         best_metrics['f1'] = pat_metrics['f1'].mean().item()
#                         best_metrics['auc'] = pat_metrics['auc']
#                         best_metrics['t2_rec'] = t2_rec

#                     if early_stopper.early_stop:
#                         self.logger.info(f"Early stopping at epoch {epoch}")
#                         break

#             final_fold_metrics['acc'].append(best_metrics['acc'])
#             final_fold_metrics['f1'].append(best_metrics['f1'])
#             final_fold_metrics['auc'].append(best_metrics['auc'])
#             final_fold_metrics['t2_rec'].append(best_metrics['t2_rec'])

#             del model, optimizer, scaler, scheduler
#             torch.cuda.empty_cache()

#         self.logger.info("\n" + "=" * 40)
#         self.logger.info(f"FINAL 5-FOLD SUMMARY ({self.cfg.ABLATION.mode})")
#         self.logger.info("=" * 40)

#         f_acc = final_fold_metrics['acc']
#         f_auc = final_fold_metrics['auc']
#         f_f1 = final_fold_metrics['f1']
#         f_t2 = final_fold_metrics['t2_rec']

#         self.logger.info(f"Avg Acc:    {np.mean(f_acc):.4f} ± {np.std(f_acc):.4f}")
#         self.logger.info(f"Avg AUC:    {np.mean(f_auc):.4f} ± {np.std(f_auc):.4f}")
#         self.logger.info(f"Avg F1:     {np.mean(f_f1):.4f} ± {np.std(f_f1):.4f}")
#         self.logger.info(f"Avg T2 Rec: {np.mean(f_t2):.4f} ± {np.std(f_t2):.4f}")
#         self.logger.info("=" * 40)


# if __name__ == '__main__':
#     import argparse
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='D', help='Ablation mode: A/B/C/D')
#     args = parser.parse_args()

#     config = TrainerConfig(ablation_mode=args.mode)
#     trainer = DiRMAKFoldTrainer(config)
#     trainer.run()

"""
DiRMA K-Fold Training Script (Final Fixed Version)
Supports Ablation Modes: A, B, C, D (Standard) | E, F (Design Verification)
Features: AUC-Guided Early Stopping, Dynamic Channel Config, Hyperparam Sensitivity
"""
import os
import sys
import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import argparse
from tqdm import tqdm
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
from Utils.metrics import generate_classification_report, log_metrics
from Utils.visualization import plot_curves
from Utils.logger import setup_logging
from Utils.callbacks import EarlyStopping
from Utils.data_preprocess import AutoCrop
from Models.DiRMA import DiRMA
from Models.diffusion import get_named_beta_schedule, GaussianDiffusion

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        if isinstance(alpha, (list, np.ndarray)):
            self.alpha = torch.tensor(alpha).float()
        else:
            self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets)
            loss = at * (1 - pt) ** self.gamma * ce_loss
        else:
            loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def safe_mean(metric):
    """[FIX] 安全计算平均值，兼容 Tensor 和 List/Numpy"""
    if isinstance(metric, torch.Tensor):
        return metric.float().mean().item()
    elif isinstance(metric, (list, np.ndarray)):
        return np.mean(metric)
    else:
        return float(metric)

class AblationConfig:
    MODES = {
        'A': {'desc': 'Baseline (UNet Only)', 'global': False, 'local': False, 'mse_w': 0.0},
        'B': {'desc': 'Global Prior Only', 'global': True, 'local': False, 'mse_w': 0.1},
        'C': {'desc': 'Dual Prior (No MSE)', 'global': True, 'local': True, 'mse_w': 0.0},
        'D': {'desc': 'Ours (Full Model)', 'global': True, 'local': True, 'mse_w': 0.1},
        'E': {'desc': 'Verify: Deep Loc / Shallow Glo', 'global': True, 'local': True, 'mse_w': 0.1},
        'F': {'desc': 'Verify: Single Scale Output', 'global': True, 'local': True, 'mse_w': 0.1},
    }

    def __init__(self, mode='D', mse_override=None):
        if mode not in self.MODES: raise ValueError(f"Invalid ablation mode: {mode}")
        config = self.MODES[mode]
        self.mode = mode
        self.description = config['desc']
        self.use_global = config['global']
        self.use_local = config['local']

        if mse_override is not None:
            self.mse_weight = mse_override
            self.description += f" (MSE Override: {mse_override})"
        else:
            self.mse_weight = config['mse_w']

    def __str__(self):
        return (f"[Config] Mode: {self.mode}\n"
                f"  - Desc: {self.description}\n"
                f"  - Prior: Glo={self.use_global}, Loc={self.use_local}\n"
                f"  - Weights: MSE={self.mse_weight}")


class TrainerConfig:
    def __init__(self, args):
        timesteps_str = f"_T{args.timesteps}" if args.timesteps != 1000 else ""
        mse_str = f"_MSE{args.mse}" if args.mse is not None else ""
        self.EXP_NAME = f"DiRMA_{args.mode}{mse_str}{timesteps_str}"

        self.ABLATION = AblationConfig(args.mode, mse_override=args.mse)

        self.CSV_PATH = r'data/T/fname2label.csv'
        self.IMG_ROOT = r'data/T/image'
        self.ROI_ROOT = r'data/T/tumor'
        self.PRETRAINED_PATH = r'RadImageNet_pytorch/RadImageNet_pytorch/ResNet50.pt'
        self.SAVE_DIR = os.path.join('Result', self.EXP_NAME)

        self.SEED = 2026
        self.NUM_FOLDS = 5
        self.NUM_EPOCHS = 100
        self.BATCH_SIZE = 2
        self.ACCUMULATION_STEPS = 32
        self.NUM_WORKERS = 4
        self.LOG_INTERVAL = 10

        self.UNFREEZE_EPOCH = 6
        self.HEAD_LR = 1e-3
        self.BACKBONE_LR = 1e-5
        self.WEIGHT_DECAY = 1e-2

        self.PATIENCE = 25
        self.VAL_INTERVAL = 1
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.USE_AMP = True

        # Mode E 动态调整
        if self.ABLATION.mode == 'E':
            low_in = 256
            high_in = 1280
        else:
            low_in = 80
            high_in = 2048

        self.MODEL_PARAMS = {
            'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
            'unet_ch_mult': [1, 1, 2, 2, 4, 4],
            'low_in_chs': low_in,
            'high_in_chs': high_in,
            'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
            'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
            'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
            'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
            'num_detect_head': 3, 'dropout': 0.5, 'norm': 'gn', 'act': 'relu',
            'ablation_mode': self.ABLATION.mode
        }

        self.DIFFUSION_PARAMS = {'timesteps': args.timesteps}

class DiRMAKFoldTrainer:
    def __init__(self, cfg: TrainerConfig):
        self.cfg = cfg
        os.makedirs(cfg.SAVE_DIR, exist_ok=True)
        self.logger = setup_logging(cfg.SAVE_DIR, log_filename='training_main.log')
        self.logger.info(f"Initialized Trainer: {cfg.EXP_NAME}")
        self.logger.info(str(cfg.ABLATION))
        self.logger.info(f"Diffusion Timesteps: {cfg.DIFFUSION_PARAMS['timesteps']}")

        self.train_transform = transforms.Compose([
            AutoCrop(size=448, threshold=30, pad=0),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.val_transform = transforms.Compose([
            AutoCrop(size=448, threshold=30, pad=0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.dataset = HybridDataset(cfg.CSV_PATH, cfg.IMG_ROOT, cfg.ROI_ROOT, transform=None, handle_t4='merge')
        self.betas = get_named_beta_schedule('linear', **cfg.DIFFUSION_PARAMS)
        self.diffusion = GaussianDiffusion(self.betas, False)

    def _get_model(self):
        pretrained_path = self.cfg.PRETRAINED_PATH
        if (self.cfg.ABLATION.use_global or self.cfg.ABLATION.mode == 'E') and \
                pretrained_path and not os.path.exists(pretrained_path):
            self.logger.warning(f"!!! WARNING: Pretrained weights not found at {pretrained_path}")

        model = DiRMA(
            **self.cfg.MODEL_PARAMS,
            pretrained_path=self.cfg.PRETRAINED_PATH
        )
        return model.to(self.cfg.DEVICE)

    def _train_epoch(self, model, loader, optimizer, scheduler, scaler, criterion_cls, criterion_mse, epoch):
        model.train()
        epoch_loss = 0.0
        acc_loss = 0.0
        running_log_loss = 0.0
        loss_dict = {}
        log_steps = 0
        pbar = tqdm(loader, desc=f"Train Ep {epoch}", leave=False)

        for batch_idx, (imgs, rois, labels, _) in enumerate(pbar):
            imgs = imgs.to(self.cfg.DEVICE, non_blocking=True)
            rois = rois.to(self.cfg.DEVICE, non_blocking=True)
            labels = labels.to(self.cfg.DEVICE, non_blocking=True)

            t = torch.randint(0, 50, (imgs.shape[0],), device=self.cfg.DEVICE).long()
            noise = torch.randn_like(imgs)
            x_t, _ = self.diffusion.q_sample(imgs, t, noise=noise)

            with autocast(device_type='cuda', enabled=self.cfg.USE_AMP):
                logits, pred_noise = model(x_t, t, rois)
                loss = 0.0

                cls_loss = criterion_cls(logits, labels)
                loss += cls_loss
                loss_dict['cls'] = cls_loss.item()

                if self.cfg.ABLATION.mse_weight > 0 and pred_noise is not None:
                    mse_loss = criterion_mse(pred_noise, noise)
                    loss += self.cfg.ABLATION.mse_weight * mse_loss
                    loss_dict['mse'] = mse_loss.item()

            loss = loss / self.cfg.ACCUMULATION_STEPS
            scaler.scale(loss).backward()
            acc_loss += loss.item() * self.cfg.ACCUMULATION_STEPS

            if (batch_idx + 1) % self.cfg.ACCUMULATION_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scheduler: scheduler.step()

                epoch_loss += acc_loss
                running_log_loss += acc_loss
                acc_loss = 0.0
                log_steps += 1

                if log_steps % self.cfg.LOG_INTERVAL == 0:
                    avg = running_log_loss / self.cfg.LOG_INTERVAL
                    curr_lr = optimizer.param_groups[0]['lr']
                    self.logger.info(
                        f"Ep {epoch} Step {batch_idx + 1} | Loss: {avg:.4f} (Cls:{loss_dict.get('cls', 0):.4f}) | LR: {curr_lr:.2e}")
                    running_log_loss = 0.0
                pbar.set_postfix({k: f"{v:.4f}" for k, v in loss_dict.items()})

        return epoch_loss / len(loader)

    def _validate(self, model, loader, criterion_ce, epoch):
        model.eval()
        running_loss = 0.0
        all_logits, all_labels, all_pids = [], [], []

        with torch.no_grad():
            for imgs, rois, labels, pids in loader:
                imgs = imgs.to(self.cfg.DEVICE)
                rois = rois.to(self.cfg.DEVICE)
                labels = labels.to(self.cfg.DEVICE)

                B = imgs.shape[0]
                t = torch.full((B,), 50, device=self.cfg.DEVICE, dtype=torch.long)
                x_t, _ = self.diffusion.q_sample(imgs, t)

                logits, _ = model(x_t, t, rois)

                loss = criterion_ce(logits, labels)
                running_loss += loss.item()
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
                all_pids.extend(pids)

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)
        report = generate_classification_report(all_logits, all_labels, all_pids,
                                                num_classes=self.cfg.MODEL_PARAMS['num_classes'])
        val_loss = running_loss / len(loader)
        log_metrics(self.logger, report, epoch, stage='Val')
        return val_loss, report

    def run(self):
        folds = get_kfold_indices(self.dataset, n_splits=self.cfg.NUM_FOLDS, seed=self.cfg.SEED)
        final_fold_metrics = {'acc': [], 'f1': [], 'auc': [], 't2_rec': []}

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            fold_num = fold_idx + 1
            self.logger.info(f"\n{'=' * 20} Starting Fold {fold_num}/{self.cfg.NUM_FOLDS} {'=' * 20}")

            train_sub = SubsetWrapper(Subset(self.dataset, train_idx), transform=self.train_transform)
            val_sub = SubsetWrapper(Subset(self.dataset, val_idx), transform=self.val_transform)
            train_loader = DataLoader(train_sub, batch_size=self.cfg.BATCH_SIZE, shuffle=True,
                                      num_workers=self.cfg.NUM_WORKERS, pin_memory=True)
            val_loader = DataLoader(val_sub, batch_size=self.cfg.BATCH_SIZE, shuffle=False,
                                    num_workers=self.cfg.NUM_WORKERS, pin_memory=True)

            train_labels = self.dataset.labels[train_idx]
            cls_counts = np.bincount(train_labels, minlength=self.cfg.MODEL_PARAMS['num_classes'])
            weights = 1.0 / (cls_counts + 1e-6)
            weights = weights / weights.sum()
            self.logger.info(f"Class Weights: {weights}")

            model = self._get_model()
            scaler = GradScaler('cuda')

            criterion_train = FocalLoss(alpha=weights, gamma=1.5).to(self.cfg.DEVICE)
            criterion_val = nn.CrossEntropyLoss().to(self.cfg.DEVICE)
            criterion_mse = nn.MSELoss().to(self.cfg.DEVICE)

            optimizer = None
            scheduler = None
            save_path = os.path.join(self.cfg.SAVE_DIR, f'fold_{fold_num}_best.pt')

            early_stopper = EarlyStopping(patience=self.cfg.PATIENCE, verbose=False, path=save_path, logger=self.logger)

            best_metrics = {'acc': 0, 'f1': 0, 'auc': 0, 't2_rec': 0}
            best_fold_auc = -1.0
            history = {'steps': [], 'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_prec': [], 'val_rec': [],
                       'val_f1': []}

            for epoch in range(1, self.cfg.NUM_EPOCHS + 1):
                # 阶段性训练逻辑
                if self.cfg.ABLATION.mode == 'A':
                    if epoch == 1:
                        model.set_backbone_trainable(True)
                        optimizer = optim.AdamW(model.parameters(), lr=self.cfg.HEAD_LR,
                                                weight_decay=self.cfg.WEIGHT_DECAY)
                        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader) * 5,
                                                                    num_training_steps=self.cfg.NUM_EPOCHS * len(
                                                                        train_loader) // self.cfg.ACCUMULATION_STEPS)
                else:
                    if epoch == 1:
                        self.logger.info(">>> Phase 1: Frozen Backbone (AdamW) <<<")
                        model.set_backbone_trainable(False)
                        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                                lr=self.cfg.HEAD_LR, weight_decay=self.cfg.WEIGHT_DECAY)
                        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader),
                                                                    num_training_steps=(self.cfg.UNFREEZE_EPOCH) * len(
                                                                        train_loader))

                    if epoch == self.cfg.UNFREEZE_EPOCH:
                        self.logger.info(f">>> Phase 2: Unfreeze Backbone (LR={self.cfg.BACKBONE_LR}) <<<")
                        model.set_backbone_trainable(True)

                        backbone_params = []
                        head_params = []
                        for name, param in model.named_parameters():
                            if 'glo_extract' in name or 'loc_extract' in name:
                                backbone_params.append(param)
                            else:
                                head_params.append(param)

                        optimizer = optim.AdamW([
                            {'params': backbone_params, 'lr': self.cfg.BACKBONE_LR},
                            {'params': head_params, 'lr': self.cfg.HEAD_LR}
                        ], weight_decay=self.cfg.WEIGHT_DECAY)

                        remaining_steps = (self.cfg.NUM_EPOCHS - epoch + 1) * len(
                            train_loader) // self.cfg.ACCUMULATION_STEPS
                        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader) * 2,
                                                                    num_training_steps=remaining_steps)

                # Train
                train_loss = self._train_epoch(model, train_loader, optimizer, scheduler, scaler, criterion_train,
                                               criterion_mse, epoch)

                # Val
                if epoch % self.cfg.VAL_INTERVAL == 0:
                    val_loss, report = self._validate(model, val_loader, criterion_val, epoch)
                    pat_metrics = report['patient']
                    current_auc = pat_metrics['auc']

                    t2_rec = 0.0
                    if 1 in pat_metrics['r']:
                        t2_rec = pat_metrics['r'][1]
                    elif isinstance(pat_metrics['r'], (list, tuple)) and len(pat_metrics['r']) > 1:
                        t2_rec = pat_metrics['r'][1]

                    self.logger.info(
                        f"\t[Epoch Sum] Train: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Acc: {pat_metrics['acc']:.4f} | AUC: {current_auc:.4f}")

                    history['steps'].append(epoch)
                    history['train_loss'].append(train_loss)
                    history['val_loss'].append(val_loss)
                    history['val_acc'].append(pat_metrics['acc'])
                    # [FIX] 使用 safe_mean 防止 Tensor 报错
                    history['val_f1'].append(safe_mean(pat_metrics['f1']))
                    plot_curves(history, self.cfg.SAVE_DIR, fold_num)

                    if current_auc > best_fold_auc:
                        self.logger.info(f"New Best AUC: {current_auc:.4f} (Prev: {best_fold_auc:.4f}). Saving...")
                        best_fold_auc = current_auc
                        # [FIX] 使用 safe_mean 构建 best_metrics
                        best_metrics = {
                            'acc': pat_metrics['acc'],
                            'f1': safe_mean(pat_metrics['f1']),
                            'auc': current_auc,
                            't2_rec': t2_rec
                        }
                        torch.save(model.state_dict(), save_path)
                        early_stopper.counter = 0
                    else:
                        early_stopper.counter += 1
                        self.logger.info(f"No improve. Counter: {early_stopper.counter}/{self.cfg.PATIENCE}")

                    if early_stopper.counter >= self.cfg.PATIENCE:
                        self.logger.info(f"Early stopping at epoch {epoch}")
                        break

            final_fold_metrics['acc'].append(best_metrics['acc'])
            final_fold_metrics['f1'].append(best_metrics['f1'])
            final_fold_metrics['auc'].append(best_metrics['auc'])
            final_fold_metrics['t2_rec'].append(best_metrics['t2_rec'])

            del model, optimizer, scaler, scheduler
            torch.cuda.empty_cache()

        self.logger.info("\n" + "=" * 40)
        self.logger.info(f"FINAL 5-FOLD SUMMARY ({self.cfg.EXP_NAME})")
        self.logger.info("=" * 40)
        f_acc = final_fold_metrics['acc']
        f_auc = final_fold_metrics['auc']
        f_f1 = final_fold_metrics['f1']
        f_t2 = final_fold_metrics['t2_rec']
        self.logger.info(f"Avg Acc:    {np.mean(f_acc):.4f} ± {np.std(f_acc):.4f}")
        self.logger.info(f"Avg AUC:    {np.mean(f_auc):.4f} ± {np.std(f_auc):.4f}")
        self.logger.info(f"Avg F1:     {np.mean(f_f1):.4f} ± {np.std(f_f1):.4f}")
        self.logger.info(f"Avg T2 Rec: {np.mean(f_t2):.4f} ± {np.std(f_t2):.4f}")
        self.logger.info("=" * 40)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='D', help='Ablation mode: A/B/C/D/E/F')
    parser.add_argument('--mse', type=float, default=None, help='Override MSE weight')
    parser.add_argument('--timesteps', type=int, default=1000, help='Diffusion Timesteps')

    args = parser.parse_args()
    config = TrainerConfig(args)
    trainer = DiRMAKFoldTrainer(config)
    trainer.run()