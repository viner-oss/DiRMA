import torch
from torch import nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)): self.alpha = torch.Tensor([alpha, 1-alpha])
        if isinstance(alpha, list): self.alpha = torch.Tensor(alpha)
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = torch.nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LogitAdjustmentLoss(nn.Module):
    def __init__(self, cls_num_list, tau=1.0):
        super(LogitAdjustmentLoss, self).__init__()
        cls_num_list = torch.tensor(cls_num_list, dtype=torch.float32)

        prior = cls_num_list / cls_num_list.sum()

        log_prior = torch.log(prior + 1e-8)

        self.register_buffer('log_prior', log_prior)

        self.tau = tau

    def forward(self, logits, targets):
        adjusted_logits = logits + self.tau * self.log_prior
        return F.cross_entropy(adjusted_logits, targets)