import torch
import logging
import numpy as np
from collections import defaultdict
from torchmetrics.functional import (
    accuracy, precision, recall, f1_score, auroc, confusion_matrix
)

def compute_accuracy(preds, target, num_classes=3, average='macro'):
    return accuracy(preds, target, task="multiclass", num_classes=num_classes, average=average)

def compute_auc_roc(preds, target, num_classes=3, average='macro'):
    return auroc(preds, target, task="multiclass", num_classes=num_classes, average=average)

def compute_metrics_per_class(preds, target, num_classes=3):
    p = precision(preds, target, task="multiclass", num_classes=num_classes, average=None)
    r = recall(preds, target, task="multiclass", num_classes=num_classes, average=None)
    f1 = f1_score(preds, target, task="multiclass", num_classes=num_classes, average=None)
    return p, r, f1

def compute_cm(preds, target, num_classes=3):
    return confusion_matrix(preds, target, task="multiclass", num_classes=num_classes)

def aggregate_patient_predictions(slice_probs, slice_targets, patient_ids):
    pid_to_probs = defaultdict(list)
    pid_to_target = {}

    for prob, tgt, pid in zip(slice_probs, slice_targets, patient_ids):
        pid_to_probs[pid].append(prob)
        pid_to_target[pid] = tgt

    patient_probs_list = []
    patient_targets_list = []

    for pid in sorted(pid_to_probs.keys()):
        stack_probs = torch.stack(pid_to_probs[pid])
        avg_prob = torch.mean(stack_probs, dim=0)

        patient_probs_list.append(avg_prob)
        patient_targets_list.append(pid_to_target[pid])

    return (torch.stack(patient_probs_list),
            torch.stack(patient_targets_list))

def generate_classification_report(logits, targets, patient_ids, num_classes=3):
    if logits.device != targets.device:
        logits = logits.to(targets.device)

    slice_probs = torch.softmax(logits, dim=1)
    slice_preds = torch.argmax(logits, dim=1)

    # === A. Slice Level Metrics ===
    s_acc = compute_accuracy(slice_preds, targets, num_classes)
    try:
        s_auc = compute_auc_roc(slice_probs, targets, num_classes)
    except:
        s_auc = torch.tensor(0.0)
    s_p, s_r, s_f1 = compute_metrics_per_class(slice_preds, targets, num_classes)
    s_cm = compute_cm(slice_preds, targets, num_classes)

    # === B. Patient Level Metrics ===
    pat_probs, pat_targets = aggregate_patient_predictions(slice_probs, targets, patient_ids)
    pat_preds = torch.argmax(pat_probs, dim=1)

    p_acc = compute_accuracy(pat_preds, pat_targets, num_classes)
    try:
        p_auc = compute_auc_roc(pat_probs, pat_targets, num_classes)
    except:
        p_auc = torch.tensor(0.0)
    p_p, p_r, p_f1 = compute_metrics_per_class(pat_preds, pat_targets, num_classes)
    p_cm = compute_cm(pat_preds, pat_targets, num_classes)

    report = {
        "slice": {
            "acc": s_acc.item(), "auc": s_auc.item(), "cm": s_cm.cpu().numpy().tolist(),
            "p": s_p, "r": s_r, "f1": s_f1
        },
        "patient": {
            "acc": p_acc.item(), "auc": p_auc.item(), "cm": p_cm.cpu().numpy().tolist(),
            "p": p_p, "r": p_r, "f1": p_f1
        }
    }
    return report

def log_metrics(logger, report, epoch, stage='Val'):
    logger.info(f"\n{'='*20} {stage} Report (Epoch {epoch}) {'='*20}")

    def _log_level(level_name, data):
        logger.info(f"--- [{level_name} Level] ---")
        logger.info(f"Overall -> Acc: {data['acc']:.4f} | AUC: {data['auc']:.4f}")

        cm = data['cm']
        logger.info(f"Confusion Matrix (Raw): {cm}")

        logger.info(f"{'Class':<8} | {'Prec':<8} | {'Recall':<8} | {'F1':<8}")
        logger.info("-" * 40)
        classes = ["T1", "T2", "T3"]
        for i, cls in enumerate(classes):
            p = data['p'][i].item()
            r = data['r'][i].item()
            f1 = data['f1'][i].item()
            logger.info(f"{cls:<8} | {p:.4f}   | {r:.4f}   | {f1:.4f}")
        logger.info("")

    _log_level("Slice", report['slice'])
    _log_level("Patient", report['patient'])
    logger.info("="*60 + "\n")