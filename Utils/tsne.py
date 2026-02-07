import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

# 引入你的项目模块
from Utils.dataset import HybridDataset, SubsetWrapper, get_kfold_indices
from Utils.data_preprocess import AutoCrop
from Models.DiRMA import DiRMA

# ==============================================================================
# 1. 配置区域 (保持与训练一致)
# ==============================================================================
CONFIG = {
    'SEED': 2026,
    'CSV_PATH': r'data/T/fname2label.csv',
    'IMG_ROOT': r'data/T/image',
    'ROI_ROOT': r'data/T/tumor',
    'WEIGHT_PATH': r'Result/DiRMA_AdamW_AUC_Guided_D/fold_1_best.pt',  # 使用效果最好的 Fold 1
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'BATCH_SIZE': 32,  # 推理可以大一点

    # 模型参数
    'MODEL_PARAMS': {
        'image_size': 448, 'init_ch': 3, 'unet_base_chs': 64, 'out_chs': 3,
        'unet_ch_mult': [1, 1, 2, 2, 4, 4],
        'low_in_chs': 80, 'high_in_chs': 2048,
        'attn_resolution': [], 'num_res_block': 2, 'num_attn_heads': 8,
        'num_attn_head_chs': -1, 'num_heads_upsample': -1, 'conv_resample': True,
        'use_fp16': False, 'use_scale_shift_norm': True, 'use_resblock_updown': True,
        'use_new_attn_order': False, 'detect_base_chs': 64, 'num_classes': 3,
        'num_detect_head': 3, 'dropout': 0.0,  # 推理时 Dropout 无效，设为 0
        'norm': 'gn', 'act': 'relu',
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
# 2. 特征提取器
# ==============================================================================
class FeatureExtractor:
    def __init__(self, model):
        self.model = model
        self.features = []

        # --- 注册 Hook ---
        # DiRMA.output 是 DetectHead
        # DetectHead.mlp 是 nn.Sequential:
        # [0]: Linear (Input -> 64)
        # [1]: ReLU  <-- 我们提取这里的输出 (64维特征)
        # [2]: Dropout
        # [3]: Linear (64 -> 3)
        self.hook = model.output.mlp[1].register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        # output shape: [Batch, 64]
        self.features.append(output.detach().cpu().numpy())

    def remove(self):
        self.hook.remove()


def extract_features(dataset, val_idx):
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

    # 准备数据加载器
    val_sub = SubsetWrapper(Subset(dataset, val_idx), transform=val_transform)
    val_loader = DataLoader(val_sub, batch_size=CONFIG['BATCH_SIZE'], shuffle=False, num_workers=2)

    # 初始化提取器
    extractor = FeatureExtractor(model)
    all_labels = []

    print("[Info] Extracting features from Validation Set...")
    with torch.no_grad():
        for imgs, rois, labels, _ in tqdm(val_loader):
            imgs = imgs.to(CONFIG['DEVICE'])
            rois = rois.to(CONFIG['DEVICE'])

            # 构造时间步 t=50
            t = torch.full((imgs.shape[0],), 50, device=CONFIG['DEVICE'], dtype=torch.long)

            # 前向传播 (Hook 会自动捕获特征)
            _ = model(imgs, t, rois)

            # 收集标签 (处理 label 可能是 tensor 或 int 的情况)
            if isinstance(labels, torch.Tensor):
                all_labels.extend(labels.cpu().numpy())
            else:
                all_labels.extend(labels)

    # 整理数据
    extractor.remove()
    features = np.concatenate(extractor.features, axis=0)  # [N, 64]
    labels = np.array(all_labels)  # [N]

    print(f"[Info] Extracted Features Shape: {features.shape}")
    return features, labels


# ==============================================================================
# 3. t-SNE 计算与绘图
# ==============================================================================
def plot_tsne(features, labels, save_name='tsne_plot.png'):
    print("[Info] Computing t-SNE (this may take a moment)...")

    # t-SNE 参数配置
    tsne = TSNE(
        n_components=2,
        perplexity=30,  # 邻近点数量，通常 5-50 之间
        learning_rate=200,
        init='pca',  # PCA 初始化通常更稳定
        random_state=CONFIG['SEED'],
        n_jobs=-1  # 使用所有 CPU 核心
    )

    tsne_results = tsne.fit_transform(features)

    # 绘图配置
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")

    # 映射类别名称
    class_names = {0: 'T1', 1: 'T2', 2: 'T3'}
    label_names = [class_names[l] for l in labels]

    # 绘制散点图
    palette = sns.color_palette("bright", 3)  # T1, T2, T3 颜色鲜明
    sns.scatterplot(
        x=tsne_results[:, 0],
        y=tsne_results[:, 1],
        hue=label_names,
        palette=palette,
        style=label_names,  # 不同类别不同形状
        s=80,  # 点的大小
        alpha=0.8,  # 透明度
        edgecolor='w'  # 描边
    )

    plt.title(f"t-SNE Visualization of DiRMA Features (Fold 1)", fontsize=16, weight='bold')
    plt.xlabel("t-SNE Dim 1", fontsize=12)
    plt.ylabel("t-SNE Dim 2", fontsize=12)
    plt.legend(title='T-Stage', title_fontsize='13', fontsize='11', loc='best')

    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    print(f"[Done] t-SNE plot saved to {save_name}")
    plt.close()


# ==============================================================================
# 4. 主程序
# ==============================================================================
if __name__ == "__main__":
    # 确保随机性可复现
    np.random.seed(CONFIG['SEED'])
    torch.manual_seed(CONFIG['SEED'])

    # 1. 准备数据集
    dataset = HybridDataset(CONFIG['CSV_PATH'], CONFIG['IMG_ROOT'], CONFIG['ROI_ROOT'], transform=None,
                            handle_t4='merge')
    folds = get_kfold_indices(dataset, n_splits=5, seed=CONFIG['SEED'])
    _, val_idx = folds[0]  # 获取 Fold 1 验证集

    # 2. 提取特征
    features, labels = extract_features(dataset, val_idx)

    # 3. 绘制 t-SNE
    plot_tsne(features, labels, save_name='DiRMA_Fold1_tSNE.png')