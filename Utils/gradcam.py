import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


class DiRMAGradCAM:
    def __init__(self, model, target_layer_name=None):
        """
        DiRMA 专用 Grad-CAM
        :param model: 你的 DiRMA 实例
        :param target_layer_name: (str) 要可视化的层名。如果不传，默认自动找 backbone 的最后一层。
        """
        self.model = model.eval()
        self.gradients = None
        self.activations = None
        self.target_layer_name = target_layer_name

        # 自动挂载 Hook
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        # 默认钩取 U-Net Decoder 的最后一个输出块
        # DiRMA -> backbone (Unet) -> output_blocks (ModuleList) -> 最后一个 Block
        target_layer = None

        if self.target_layer_name:
            # 如果指定了层名，尝试查找
            for name, module in self.model.named_modules():
                if name == self.target_layer_name:
                    target_layer = module
                    break
        else:
            # 默认策略：钩取 Unet Decoder 的最后一层 (分辨率最高，特征最丰富)
            # 注意：output_blocks[-1] 输出的是最终用于分类的高分辨率特征
            target_layer = self.model.backbone.output_blocks[-1]
            print(f"[GradCAM] Auto-selected target layer: backbone.output_blocks[-1]")

        if target_layer is None:
            raise ValueError(f"Cannot find target layer. Please check model structure.")

        # 注册钩子
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def forward(self, x, t, rois, class_idx=None):
        """
        计算 CAM
        :param x: 输入图像 tensor [1, 3, H, W]
        :param t: 时间步 tensor [1]
        :param rois: ROI tensor [1, 3, H, W]
        :param class_idx: (int) 想看哪个类别的热力图。如果不传，默认看预测概率最高的那个类。
        """
        # 1. 前向传播
        logits, _ = self.model(x, t, rois)

        if class_idx is None:
            class_idx = torch.argmax(logits, dim=1).item()
            print(f"[GradCAM] Visualizing predicted class: {class_idx}")

        # 2. 反向传播
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # 3. 生成 CAM (Gradient-weighted Class Activation Mapping)
        # gradients: [1, C, H, W], activations: [1, C, H, W]
        gradients = self.gradients
        activations = self.activations

        # Global Average Pooling over gradients (获取权重 alpha)
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # 加权求和: sum(weights * activations)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # [1, 1, H, W]

        # ReLU: 我们只对正向影响感兴趣
        cam = F.relu(cam)

        # 归一化到 0-1
        cam = cam - torch.min(cam)
        cam = cam / (torch.max(cam) + 1e-7)

        # 转换为 numpy 图片
        cam_np = cam.detach().cpu().numpy()[0, 0]  # [H, W] feature map size

        # Resize 到原图尺寸
        img_h, img_w = x.shape[2], x.shape[3]
        cam_resized = cv2.resize(cam_np, (img_w, img_h))

        return cam_resized, class_idx


def show_cam_on_image(img_tensor, mask):
    """
    将热力图叠加到原图上
    :param img_tensor: [1, 3, H, W], 已经 Normalize 过的 tensor
    :param mask: [H, W], 0-1 之间的 CAM mask
    """
    # 1. 反归一化 (ImageNet Mean/Std)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img_np = img_tensor.cpu().numpy()[0].transpose(1, 2, 0)  # [H, W, 3]
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    # 2. 热力图伪彩色处理
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    # OpenCV 也是 BGR，这里需要转一下 RGB 以便 matplotlib 显示
    heatmap = heatmap[..., ::-1]

    # 3. 叠加
    cam = heatmap * 0.4 + img_np * 0.6
    cam = cam / np.max(cam)

    return np.uint8(255 * cam), np.uint8(255 * img_np)


if __name__ == "__main__":
    import os
import cv2
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset
from torchvision import transforms
from PIL import Image

# 引入你的项目模块
from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
from Utils.data_preprocess import AutoCrop
from Utils.gradcam import DiRMAGradCAM, show_cam_on_image
from Models.DiRMA import DiRMA

# ==============================================================================
# 1. 配置区域
# ==============================================================================
CONFIG = {
    'SEED': 2026,
    'CSV_PATH': r'data/T/fname2label.csv',
    'IMG_ROOT': r'data/T/image',
    'ROI_ROOT': r'data/T/tumor',
    # 请确认这个路径是否正确，如果不正确请修改
    'WEIGHT_PATH': r'Result/DiRMA_AdamW_AUC_Guided_D/fold_4_best.pt',
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'NUM_CLASSES': 3,
    'SAMPLES_PER_CLASS': 3,

    # 模型参数 (Mode D)
    'MODEL_PARAMS': {
        'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
        'unet_ch_mult': [1, 1, 2, 2, 4, 4],
        'low_in_chs': 80, 'high_in_chs': 2048,
        'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
        'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
        'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
        'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
        'num_detect_head': 3, 'dropout': 0.5, 'norm': 'gn', 'act': 'relu',
        'ablation_mode': 'D'
    }
}

# 预处理
val_transform = transforms.Compose([
    AutoCrop(size=448, threshold=30, pad=0),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ==============================================================================
# 2. 核心功能函数
# ==============================================================================
def load_model_and_dataset():
    print(f"[Info] Loading Dataset...")
    dataset = HybridDataset(CONFIG['CSV_PATH'], CONFIG['IMG_ROOT'], CONFIG['ROI_ROOT'], transform=None,
                            handle_t4='merge')

    # 获取 Fold 1 的验证集索引
    folds = get_kfold_indices(dataset, n_splits=5, seed=CONFIG['SEED'])
    train_idx, val_idx = folds[0]

    print(f"[Info] Fold 1 Validation Set Size: {len(val_idx)}")

    print(f"[Info] Loading Model from {CONFIG['WEIGHT_PATH']}...")
    model = DiRMA(**CONFIG['MODEL_PARAMS'])

    # 加载权重
    state_dict = torch.load(CONFIG['WEIGHT_PATH'], map_location=CONFIG['DEVICE'])
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.to(CONFIG['DEVICE'])
    model.eval()

    return model, dataset, val_idx


def sample_images_by_class(dataset, val_indices, samples_per_class=3):
    """
    [修正] 增加了对 label 类型的健壮性判断
    """
    class_indices = {0: [], 1: [], 2: []}

    print("[Info] Scanning validation set labels...")
    for idx in val_indices:
        _, _, label, _ = dataset[idx]

        # [修正点] 兼容 int 和 Tensor
        if hasattr(label, 'item'):
            label_item = label.item()
        else:
            label_item = int(label)

        if label_item in class_indices:
            class_indices[label_item].append(idx)

    selected_indices = []
    print("\n[Info] Sampling from Validation Set:")
    for cls in [0, 1, 2]:
        indices = class_indices[cls]
        if len(indices) == 0:
            print(f"  - Warning: No samples found for Class T{cls + 1}")
            continue

        k = min(len(indices), samples_per_class)
        sampled = random.sample(indices, k)
        selected_indices.extend(sampled)
        print(f"  - Class T{cls + 1}: {len(indices)} val samples found, selected {k}.")

    return selected_indices


def run_gradcam(model, dataset, indices):
    grad_cam = DiRMAGradCAM(model)

    # 准备画板
    num_imgs = len(indices)
    cols = 4  # Original, ROI, Heatmap, Overlay
    fig, axes = plt.subplots(num_imgs, cols, figsize=(16, 4 * num_imgs))

    # 如果只有一张图，axes 需要处理一下
    if num_imgs == 1:
        axes = np.array([axes])
    elif num_imgs > 1 and len(axes.shape) == 1:  # 处理一维数组情况
        axes = axes.reshape(num_imgs, cols)

    print("\n[Info] Running Grad-CAM Inference...")

    for i, idx in enumerate(indices):
        # 1. 获取原始数据 (Raw)
        raw_img, raw_roi, label_val, pid = dataset[idx]

        # [修正点] 兼容 int 和 Tensor
        if hasattr(label_val, 'item'):
            gt_label = label_val.item()
        else:
            gt_label = int(label_val)

        # 2. 预处理 (Transform)
        input_tensor = val_transform(raw_img).unsqueeze(0).to(CONFIG['DEVICE'])  # [1, 3, 448, 448]

        # ROI 处理
        roi_pil = raw_roi
        cropper = AutoCrop(size=448, threshold=30, pad=0)
        roi_cropped = cropper(roi_pil)
        roi_tensor = transforms.ToTensor()(roi_cropped).unsqueeze(0).to(CONFIG['DEVICE'])

        # 3. 构造时间步 t
        t = torch.tensor([50]).long().to(CONFIG['DEVICE'])

        # 4. 模型预测
        with torch.no_grad():
            logits, _ = model(input_tensor, t, roi_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_label = torch.argmax(probs, dim=1).item()
            conf = probs[0, pred_label].item()

        # 5. 生成 Grad-CAM (针对预测类别)
        cam_mask, _ = grad_cam.forward(input_tensor, t, roi_tensor, class_idx=pred_label)

        # 6. 可视化生成
        vis_overlay, vis_origin = show_cam_on_image(input_tensor, cam_mask)

        # 7. 绘图
        ax_row = axes[i] if num_imgs > 1 else axes[0]

        # Column 1: 原始图片 (显示 Ground Truth)
        ax_row[0].imshow(vis_origin)
        ax_row[0].set_title(f"ID: {pid}\nGT: T{gt_label + 1}", fontsize=10)
        ax_row[0].axis('off')

        # Column 2: ROI (Mask)
        ax_row[1].imshow(roi_cropped, cmap='gray')
        ax_row[1].set_title("Tumor ROI", fontsize=10)
        ax_row[1].axis('off')

        # Column 3: Heatmap Only
        ax_row[2].imshow(cam_mask, cmap='jet')
        ax_row[2].set_title("Heatmap", fontsize=10)
        ax_row[2].axis('off')

        # Column 4: Overlay (显示预测结果)
        ax_row[3].imshow(vis_overlay)
        color = 'green' if pred_label == gt_label else 'red'
        title = f"Pred: T{pred_label + 1}\nConf: {conf:.2f}"
        ax_row[3].set_title(title, color=color, fontweight='bold', fontsize=10)
        ax_row[3].axis('off')

    plt.tight_layout()
    save_path = 'gradcam_visualization.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Done] Visualization saved to {save_path}")
    plt.close()


# ==============================================================================
# 3. 主程序
# ==============================================================================
if __name__ == "__main__":
    import os
import cv2
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset
from torchvision import transforms
from PIL import Image

from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
from Utils.data_preprocess import AutoCrop
from Utils.gradcam import DiRMAGradCAM, show_cam_on_image
from Models.DiRMA import DiRMA

CONFIG = {
    'SEED': 2026,
    'CSV_PATH': r'data/T/fname2label.csv',
    'IMG_ROOT': r'data/T/image',
    'ROI_ROOT': r'data/T/tumor',
    'WEIGHT_PATH': r'Result/DiRMA_AdamW_AUC_Guided_D/fold_4_best.pt',
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'NUM_CLASSES': 3,
    'SAMPLES_PER_CLASS': 3,

    'MODEL_PARAMS': {
        'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
        'unet_ch_mult': [1, 1, 2, 2, 4, 4],
        'low_in_chs': 80, 'high_in_chs': 2048,
        'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
        'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
        'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
        'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
        'num_detect_head': 3, 'dropout': 0.5, 'norm': 'gn', 'act': 'relu',
        'ablation_mode': 'D'
    }
}

val_transform = transforms.Compose([
    AutoCrop(size=448, threshold=30, pad=0),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_model_and_dataset():
    print(f"[Info] Loading Dataset...")
    dataset = HybridDataset(CONFIG['CSV_PATH'], CONFIG['IMG_ROOT'], CONFIG['ROI_ROOT'], transform=None,
                            handle_t4='merge')

    folds = get_kfold_indices(dataset, n_splits=5, seed=CONFIG['SEED'])
    train_idx, val_idx = folds[0]

    print(f"[Info] Fold 1 Validation Set Size: {len(val_idx)}")

    print(f"[Info] Loading Model from {CONFIG['WEIGHT_PATH']}...")
    model = DiRMA(**CONFIG['MODEL_PARAMS'])

    state_dict = torch.load(CONFIG['WEIGHT_PATH'], map_location=CONFIG['DEVICE'])
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.to(CONFIG['DEVICE'])
    model.eval()

    return model, dataset, val_idx


def sample_images_by_class(dataset, val_indices, samples_per_class=3):
    class_indices = {0: [], 1: [], 2: []}

    print("[Info] Scanning validation set labels...")
    for idx in val_indices:
        _, _, label, _ = dataset[idx]

        if hasattr(label, 'item'):
            label_item = label.item()
        else:
            label_item = int(label)

        if label_item in class_indices:
            class_indices[label_item].append(idx)

    selected_indices = []
    print("\n[Info] Sampling from Validation Set:")
    for cls in [0, 1, 2]:
        indices = class_indices[cls]
        if len(indices) == 0:
            print(f"  - Warning: No samples found for Class T{cls + 1}")
            continue

        k = min(len(indices), samples_per_class)
        sampled = random.sample(indices, k)
        selected_indices.extend(sampled)
        print(f"  - Class T{cls + 1}: {len(indices)} val samples found, selected {k}.")

    return selected_indices


def run_gradcam(model, dataset, indices):
    grad_cam = DiRMAGradCAM(model)

    num_imgs = len(indices)
    cols = 4
    fig, axes = plt.subplots(num_imgs, cols, figsize=(16, 4 * num_imgs))

    if num_imgs == 1:
        axes = np.array([axes])
    elif num_imgs > 1 and len(axes.shape) == 1:  # 处理一维数组情况
        axes = axes.reshape(num_imgs, cols)

    print("\n[Info] Running Grad-CAM Inference...")

    for i, idx in enumerate(indices):
        raw_img, raw_roi, label_val, pid = dataset[idx]

        if hasattr(label_val, 'item'):
            gt_label = label_val.item()
        else:
            gt_label = int(label_val)

        input_tensor = val_transform(raw_img).unsqueeze(0).to(CONFIG['DEVICE'])  # [1, 3, 448, 448]

        roi_pil = raw_roi
        cropper = AutoCrop(size=448, threshold=30, pad=0)
        roi_cropped = cropper(roi_pil)
        roi_tensor = transforms.ToTensor()(roi_cropped).unsqueeze(0).to(CONFIG['DEVICE'])

        t = torch.tensor([50]).long().to(CONFIG['DEVICE'])

        with torch.no_grad():
            logits, _ = model(input_tensor, t, roi_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_label = torch.argmax(probs, dim=1).item()
            conf = probs[0, pred_label].item()

        cam_mask, _ = grad_cam.forward(input_tensor, t, roi_tensor, class_idx=pred_label)

        vis_overlay, vis_origin = show_cam_on_image(input_tensor, cam_mask)

        ax_row = axes[i] if num_imgs > 1 else axes[0]

        ax_row[0].imshow(vis_origin)
        ax_row[0].set_title(f"ID: {pid}\nGT: T{gt_label + 1}", fontsize=10)
        ax_row[0].axis('off')

        # Column 2: ROI (Mask)
        ax_row[1].imshow(roi_cropped, cmap='gray')
        ax_row[1].set_title("Tumor ROI", fontsize=10)
        ax_row[1].axis('off')

        # Column 3: Heatmap Only
        ax_row[2].imshow(cam_mask, cmap='jet')
        ax_row[2].set_title("Heatmap", fontsize=10)
        ax_row[2].axis('off')

        # Column 4: Overlay (显示预测结果)
        ax_row[3].imshow(vis_overlay)
        color = 'green' if pred_label == gt_label else 'red'
        title = f"Pred: T{pred_label + 1}\nConf: {conf:.2f}"
        ax_row[3].set_title(title, color=color, fontweight='bold', fontsize=10)
        ax_row[3].axis('off')

    plt.tight_layout()
    save_path = 'gradcam_visualization.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Done] Visualization saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    import os
    import cv2
    import torch
    import random
    import numpy as np
    import matplotlib.pyplot as plt
    from torch.utils.data import Subset
    from torchvision import transforms
    from PIL import Image

    from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
    from Utils.data_preprocess import AutoCrop
    from Utils.gradcam import DiRMAGradCAM, show_cam_on_image
    from Models.DiRMA import DiRMA

    CONFIG = {
        'SEED': 2026,
        'CSV_PATH': r'data/T/fname2label.csv',
        'IMG_ROOT': r'data/T/image',
        'ROI_ROOT': r'data/T/tumor',
        'WEIGHT_PATH': r'Result/DiRMA_AdamW_AUC_Guided_D/fold_1_best.pt',
        'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
        'NUM_CLASSES': 3,
        'SAMPLES_PER_CLASS': 3,

        'MODEL_PARAMS': {
            'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
            'unet_ch_mult': [1, 1, 2, 2, 4, 4],
            'low_in_chs': 80, 'high_in_chs': 2048,
            'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
            'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
            'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
            'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
            'num_detect_head': 3, 'dropout': 0.5, 'norm': 'gn', 'act': 'relu',
            'ablation_mode': 'D'
        }
    }

    val_transform = transforms.Compose([
        AutoCrop(size=448, threshold=30, pad=0),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    def load_model_and_dataset():
        print(f"[Info] Loading Dataset...")
        dataset = HybridDataset(CONFIG['CSV_PATH'], CONFIG['IMG_ROOT'], CONFIG['ROI_ROOT'], transform=None,
                                handle_t4='merge')

        folds = get_kfold_indices(dataset, n_splits=5, seed=CONFIG['SEED'])
        train_idx, val_idx = folds[0]

        print(f"[Info] Fold 1 Validation Set Size: {len(val_idx)}")

        print(f"[Info] Loading Model from {CONFIG['WEIGHT_PATH']}...")
        model = DiRMA(**CONFIG['MODEL_PARAMS'])

        state_dict = torch.load(CONFIG['WEIGHT_PATH'], map_location=CONFIG['DEVICE'])
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)
        model.to(CONFIG['DEVICE'])
        model.eval()

        return model, dataset, val_idx


    def sample_images_by_class(dataset, val_indices, samples_per_class=3):
        class_indices = {0: [], 1: [], 2: []}

        print("[Info] Scanning validation set labels...")
        for idx in val_indices:
            _, _, label, _ = dataset[idx]

            if hasattr(label, 'item'):
                label_item = label.item()
            else:
                label_item = int(label)

            if label_item in class_indices:
                class_indices[label_item].append(idx)

        selected_indices = []
        print("\n[Info] Sampling from Validation Set:")
        for cls in [0, 1, 2]:
            indices = class_indices[cls]
            if len(indices) == 0:
                print(f"  - Warning: No samples found for Class T{cls + 1}")
                continue

            k = min(len(indices), samples_per_class)
            sampled = random.sample(indices, k)
            selected_indices.extend(sampled)
            print(f"  - Class T{cls + 1}: {len(indices)} val samples found, selected {k}.")

        return selected_indices


    def run_gradcam(model, dataset, indices):
        grad_cam = DiRMAGradCAM(model)

        num_imgs = len(indices)
        cols = 4
        fig, axes = plt.subplots(num_imgs, cols, figsize=(16, 4 * num_imgs))

        if num_imgs == 1:
            axes = np.array([axes])
        elif num_imgs > 1 and len(axes.shape) == 1:
            axes = axes.reshape(num_imgs, cols)

        print("\n[Info] Running Grad-CAM Inference...")

        for i, idx in enumerate(indices):
            raw_img, raw_roi, label_val, pid = dataset[idx]

            if hasattr(label_val, 'item'):
                gt_label = label_val.item()
            else:
                gt_label = int(label_val)

            input_tensor = val_transform(raw_img).unsqueeze(0).to(CONFIG['DEVICE'])  # [1, 3, 448, 448]

            roi_pil = raw_roi
            cropper = AutoCrop(size=448, threshold=30, pad=0)
            roi_cropped = cropper(roi_pil)
            roi_tensor = transforms.ToTensor()(roi_cropped).unsqueeze(0).to(CONFIG['DEVICE'])

            t = torch.tensor([50]).long().to(CONFIG['DEVICE'])

            with torch.no_grad():
                logits, _ = model(input_tensor, t, roi_tensor)
                probs = torch.softmax(logits, dim=1)
                pred_label = torch.argmax(probs, dim=1).item()
                conf = probs[0, pred_label].item()

            cam_mask, _ = grad_cam.forward(input_tensor, t, roi_tensor, class_idx=pred_label)

            vis_overlay, vis_origin = show_cam_on_image(input_tensor, cam_mask)

            ax_row = axes[i] if num_imgs > 1 else axes[0]

            ax_row[0].imshow(vis_origin)
            ax_row[0].set_title(f"ID: {pid}\nGT: T{gt_label + 1}", fontsize=10)
            ax_row[0].axis('off')

            ax_row[1].imshow(roi_cropped, cmap='gray')
            ax_row[1].set_title("Tumor ROI", fontsize=10)
            ax_row[1].axis('off')

            ax_row[2].imshow(cam_mask, cmap='jet')
            ax_row[2].set_title("Heatmap", fontsize=10)
            ax_row[2].axis('off')

            ax_row[3].imshow(vis_overlay)
            color = 'green' if pred_label == gt_label else 'red'
            title = f"Pred: T{pred_label + 1}\nConf: {conf:.2f}"
            ax_row[3].set_title(title, color=color, fontweight='bold', fontsize=10)
            ax_row[3].axis('off')

        plt.tight_layout()
        save_path = 'gradcam_visualization.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n[Done] Visualization saved to {save_path}")
        plt.close()

        random.seed(CONFIG['SEED'])
        np.random.seed(CONFIG['SEED'])
        torch.manual_seed(CONFIG['SEED'])

        model, dataset, val_idx = load_model_and_dataset()

        sample_indices = sample_images_by_class(dataset, val_idx, CONFIG['SAMPLES_PER_CLASS'])

        if len(sample_indices) > 0:
            run_gradcam(model, dataset, sample_indices)
        else:
            print("No samples selected.")