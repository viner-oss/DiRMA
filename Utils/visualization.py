import matplotlib.pyplot as plt
import os
import numpy as np

def plot_curves(history, save_dir, fold_num):
    steps = history.get('steps', [])
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])

    if len(steps) == 0 or len(train_loss) != len(steps):
        return

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'Fold {fold_num} High-Resolution Metrics', fontsize=18)

    def plot_metric(ax, data, label, color, title):
        if len(data) == len(steps):
            ax.plot(steps, data, label=label, color=color, linewidth=1.5, alpha=0.9, marker='.')
            ax.set_title(title)
            ax.set_xlabel('Global Steps')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend()

    ax_loss = axes[0, 0]

    ax_loss.plot(steps, train_loss, color='blue', alpha=0.3, label='Train Loss (Raw)')

    window_size = 5
    if len(train_loss) >= window_size:
        train_loss_smooth = np.convolve(train_loss, np.ones(window_size) / window_size, mode='same')
        if len(train_loss_smooth) == len(steps):
            ax_loss.plot(steps, train_loss_smooth, color='blue', linewidth=2, label='Train Loss (Smooth)')
    else:
        ax_loss.plot(steps, train_loss, color='blue', linewidth=2, label='Train Loss')

    if len(val_loss) == len(steps):
        ax_loss.plot(steps, val_loss, color='red', linewidth=2, marker='.', label='Val Loss')

    ax_loss.set_title('Loss Curve')
    ax_loss.set_xlabel('Global Steps')
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.5)

    if 'val_acc' in history:
        plot_metric(axes[0, 1], history['val_acc'], 'Val Acc', 'green', 'Accuracy')
    if 'val_f1' in history:
        plot_metric(axes[0, 2], history['val_f1'], 'Val F1', 'purple', 'F1 Score')
    if 'val_prec' in history:
        plot_metric(axes[1, 0], history['val_prec'], 'Val Prec', 'orange', 'Precision')
    if 'val_rec' in history:
        plot_metric(axes[1, 1], history['val_rec'], 'Val Rec', 'cyan', 'Recall')
    if 'val_t2_rec' in history:
        plot_metric(axes[1, 2], history['val_t2_rec'], 'T2 Recall', 'magenta', 'T2 Sensitivity')

    plt.tight_layout()
    try:
        save_path = os.path.join(save_dir, f'fold_{fold_num}_step_curves.png')
        plt.savefig(save_path, dpi=300)
    except Exception as e:
        print(f"Plot saving failed: {e}")
    finally:
        plt.close()