import torch
from fvcore.nn import FlopCountAnalysis

def calculate_complexity(model, inputs):
    """
    计算模型的 FLOPs 和参数量
    :param model: 待测模型 (nn.Module)
    :param inputs: 模型输入的 tuple，例如 (x, t_idx, rois)
    """
    model.eval()
    flops_counter = FlopCountAnalysis(model, inputs)
    total_flops = flops_counter.total()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"{'=' * 30}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Input Shape: {[i.shape for i in inputs if hasattr(i, 'shape')]}")
    print(f"{'-' * 30}")
    print(f"FLOPs:  {total_flops / 1e9:.4f} G (Giga)")
    print(f"Params: {total_params / 1e6:.4f} M (Million)")
    print(f"Trainable Params: {trainable_params / 1e6:.4f} M")
    print(f"{'=' * 30}")

    return total_flops, total_params

if __name__ == "__main__":
    from Models.DiRMA import DiRMA

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 模拟输入
    dummy_x = torch.randn(2, 3, 448, 448).to(device)
    dummy_rois = torch.randn(2, 3, 448, 448).to(device)
    dummy_t = torch.randint(0, 1000, (2,)).to(device)

    # 实例化 Model D (全开)
    model = DiRMA(
        image_size=448, init_ch=3, unet_base_chs=64, out_chs=3,
        unet_ch_mult=[1, 1, 2, 2, 4, 4],
        high_in_chs=2048,  # ResNet50
        low_in_chs=1280, # 默认已修正为1280
        attn_resolution=[], num_res_block=2, num_attn_heads=8, num_attn_head_chs=-1,
        num_heads_upsample=-1, conv_resample=True, use_fp16=False, use_scale_shift_norm=True,
        use_resblock_updown=True, use_new_attn_order=False,
        detect_base_chs=64, num_classes=3, num_detect_head=3, dropout=0.0, norm='bn', act='relu',
        ablation_mode='D'  # 改这里测试 A, B, C, D
    ).to(device)

    calculate_complexity(model, (dummy_x, dummy_t, dummy_rois))