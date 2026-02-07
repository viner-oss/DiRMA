import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from Models.GloExtractor import ResNet50FiLM
from Models.LocExtractor import get_shallow_efficientnet, get_deep_efficientnet
from Models.model_helper import *


def get_safe_activation(act_name):
    if act_name.lower() == 'relu':
        return nn.ReLU(inplace=False)
    elif act_name.lower() == 'silu':
        return nn.SiLU(inplace=False)
    elif act_name.lower() == 'gelu':
        return nn.GELU()
    else:
        return nn.Identity()


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim

    def forward(self, t_idx):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t_idx.device) * -emb)
        x = t_idx[:, None].float() * emb[None, :]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class TimeRoIBlock(nn.Module):
    def forward(self, x, t_emb, low_emb, high_emb): pass


class EmbSequential(nn.Sequential, TimeRoIBlock):
    def forward(self, x, t_emb=None, low_emb=None, high_emb=None):
        for layer in self:
            if isinstance(layer, TimeRoIBlock):
                x = layer(x, t_emb, low_emb, high_emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, in_chs, use_conv, out_chs=None):
        super().__init__()
        self.conv = nn.Conv2d(in_chs, out_chs or in_chs, 3, padding=1) if use_conv else None

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if self.conv: x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_chs, use_conv, out_chs=None):
        super().__init__()
        self.op = nn.Conv2d(in_chs, out_chs or in_chs, 3, stride=2, padding=1) if use_conv else nn.AvgPool2d(2)

    def forward(self, x): return self.op(x)


class ResBlock(TimeRoIBlock):
    def __init__(self, in_chs, t_emb_dims, low_emb_dims, high_emb_dims, out_chs=None,
                 norm='gn', act='silu', dropout=0.0, use_high_emb=False,
                 use_conv=False, use_scale_shift_norm=False, up=False, down=False):
        super().__init__()
        self.out_chs = out_chs or in_chs
        self.use_high_emb = use_high_emb
        self.use_scale_shift_norm = use_scale_shift_norm
        self.updown = up or down

        self.in_norm = get_norm(norm, in_chs)
        self.in_act = get_safe_activation(act)  # [FIX] Safe Act
        self.in_conv = nn.Conv2d(in_chs, self.out_chs, 3, padding=1)

        if up:
            self.h_upd, self.x_upd = Upsample(in_chs, False, self.out_chs), Upsample(in_chs, False, self.out_chs)
        elif down:
            self.h_upd, self.x_upd = Downsample(in_chs, False, self.out_chs), Downsample(in_chs, False, self.out_chs)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.t_proj = nn.Sequential(get_safe_activation(act), nn.Linear(t_emb_dims, self.out_chs))  # [FIX]
        prior_dim = high_emb_dims if use_high_emb else low_emb_dims
        self.prior_proj = nn.Sequential(get_safe_activation(act), nn.Linear(prior_dim, self.out_chs))  # [FIX]

        if self.use_scale_shift_norm:
            self.ada_gn_layer = nn.Sequential(nn.SiLU(inplace=False),
                                              zero_module(nn.Linear(self.out_chs, self.out_chs * 2)))  # [FIX]

        self.out_norm = get_norm(norm, self.out_chs)
        self.out_act = get_safe_activation(act)  # [FIX]
        self.out_dropout = nn.Dropout(dropout)
        self.out_conv = zero_module(nn.Conv2d(self.out_chs, self.out_chs, 3, padding=1))

        if self.out_chs == in_chs:
            self.res_conv = nn.Identity()
        elif use_conv:
            self.res_conv = nn.Conv2d(in_chs, self.out_chs, 3, padding=1)
        else:
            self.res_conv = nn.Conv2d(in_chs, self.out_chs, 1)

    def forward(self, x, t_emb, low_emb, high_emb):
        if self.updown:
            h = self.in_act(self.in_norm(x))
            h = self.in_conv(h)
            h = self.h_upd(h)
            x = self.x_upd(x)
        else:
            h = self.in_conv(self.in_act(self.in_norm(x)))

        t_vec = self.t_proj(t_emb)
        prior_vec = self.prior_proj(high_emb if self.use_high_emb else low_emb)
        cond_vec = t_vec + prior_vec

        if self.use_scale_shift_norm:
            style = self.ada_gn_layer(cond_vec)
            scale, shift = torch.chunk(style, 2, dim=1)
            while scale.ndim < h.ndim: scale, shift = scale[..., None], shift[..., None]
            h = self.out_norm(h) * (1 + scale) + shift
            h = self.out_conv(self.out_dropout(self.out_act(h)))
        else:
            while cond_vec.ndim < h.ndim: cond_vec = cond_vec[..., None]
            h = h + cond_vec
            h = self.out_conv(self.out_dropout(self.out_act(self.out_norm(h))))

        return self.res_conv(x) + h

class AttentionBlock(nn.Module):
    def __init__(self, in_chs, num_heads=1, num_head_channels=-1, norm='gn'):
        super().__init__()
        self.num_heads = num_heads if num_head_channels == -1 else in_chs // num_head_channels
        self.norm = get_norm(norm, in_chs)
        self.qkv = nn.Conv1d(in_chs, in_chs * 3, 1)
        self.proj_out = zero_module(nn.Conv1d(in_chs, in_chs, 1))

    def forward(self, x):
        b, c, *spatial = x.shape
        x_in = x.reshape(b, c, -1)
        q, k, v = self.qkv(self.norm(x_in)).chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, -1, x_in.shape[-1])
        k = k.reshape(b, self.num_heads, -1, x_in.shape[-1])
        v = v.reshape(b, self.num_heads, -1, x_in.shape[-1])
        attn = torch.softmax(torch.einsum('bhdn,bhdm->bhnm', q, k) * (c ** -0.5), dim=-1)
        h = torch.einsum('bhnm,bhdm->bhdn', attn, v).reshape(b, c, -1)
        h = self.proj_out(h)
        return (x.view(b, c, -1) + h).reshape(b, c, *spatial)

class ShallowResNet(nn.Module):
    def __init__(self, pretrained_path=None):
        super().__init__()
        full_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if not pretrained_path else None)
        self.features = nn.Sequential(
            full_model.conv1, full_model.bn1, full_model.relu, full_model.maxpool,
            full_model.layer1
        )
        self.out_channels = 256

    def forward(self, x, t_idx=None):
        return self.features(x)


class Unet(nn.Module):
    def __init__(self, image_size, num_classes, init_ch, base_chs, out_chs,
                 low_in_chs, high_in_chs, num_res_block, attn_resolutions, dropout,
                 ch_mult, num_heads, num_head_chs, num_heads_upsample, norm, act,
                 conv_resample, use_fp16, use_scale_shift_norm, use_resblock_updown, use_new_attn_order, **kwargs):
        super().__init__()
        self.dtype = torch.float16 if use_fp16 else torch.float32
        t_emb_dim = low_emb_dim = base_chs * 4
        high_emb_dim = base_chs * ch_mult[-1]

        # [FIX] Safe Act
        self.time_mlp = nn.Sequential(nn.Linear(base_chs, t_emb_dim), nn.SiLU(inplace=False),
                                      nn.Linear(t_emb_dim, t_emb_dim))
        self.low_mlp = nn.Sequential(nn.Linear(low_in_chs, low_emb_dim), nn.SiLU(inplace=False),
                                     nn.Linear(low_emb_dim, low_emb_dim))
        self.high_mlp = nn.Sequential(nn.Linear(high_in_chs, high_emb_dim), nn.SiLU(inplace=False),
                                      nn.Linear(high_emb_dim, high_emb_dim))

        self.t_pos_emb = SinusoidalPosEmb(base_chs)

        ch = int(ch_mult[0] * base_chs)
        self.input_blocks = nn.ModuleList([EmbSequential(nn.Conv2d(init_ch, ch, 3, padding=1))])
        input_block_chs = [ch]
        ds = 1
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_block):
                ch = int(mult * base_chs)
                layers = [
                    ResBlock(input_block_chs[-1], t_emb_dim, low_emb_dim, high_emb_dim, ch, norm, act, dropout, False,
                             False, use_scale_shift_norm)]
                if ds in attn_resolutions: layers.append(AttentionBlock(ch, num_heads))
                self.input_blocks.append(EmbSequential(*layers))
                input_block_chs.append(ch)
            if level != len(ch_mult) - 1:
                self.input_blocks.append(EmbSequential(Downsample(ch, conv_resample)))
                input_block_chs.append(ch)
                ds *= 2

        self.middle_block = EmbSequential(
            ResBlock(ch, t_emb_dim, low_emb_dim, high_emb_dim, None, norm, act, dropout, True, False,
                     use_scale_shift_norm),
            AttentionBlock(ch, num_heads),
            ResBlock(ch, t_emb_dim, low_emb_dim, high_emb_dim, None, norm, act, dropout, True, False,
                     use_scale_shift_norm)
        )

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(ch_mult))[::-1]:
            for i in range(num_res_block + 1):
                ich = input_block_chs.pop()
                ch = int(base_chs * mult)

                out_ch = ch
                if level > 0 and i == num_res_block:
                    out_ch = int(base_chs * ch_mult[level - 1])

                layers = [ResBlock(ch + ich, t_emb_dim, low_emb_dim, high_emb_dim, ch, norm, act, dropout, False, False,
                                   use_scale_shift_norm)]
                if ds in attn_resolutions: layers.append(AttentionBlock(ch, num_heads))

                if level and i == num_res_block:
                    layers.append(
                        ResBlock(ch, t_emb_dim, low_emb_dim, high_emb_dim, out_chs=out_ch, norm=norm, act=act,
                                 dropout=dropout, up=True, use_scale_shift_norm=use_scale_shift_norm)
                        if use_resblock_updown
                        else Upsample(ch, conv_resample, out_chs=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(EmbSequential(*layers))

        self.out = nn.Sequential(get_norm(norm, ch), nn.SiLU(inplace=False),
                                 zero_module(nn.Conv2d(ch, out_chs, 3, padding=1)))

    def forward(self, x, t_idx, low_semantic, high_semantic):
        t_emb = self.time_mlp(self.t_pos_emb(t_idx))
        low_eb = low_semantic.view(low_semantic.shape[0], -1) if low_semantic.ndim > 2 else low_semantic
        high_eb = high_semantic.view(high_semantic.shape[0], -1) if high_semantic.ndim > 2 else high_semantic

        low_emb = self.low_mlp(low_eb)
        high_emb = self.high_mlp(high_eb)

        h = x.type(self.dtype)
        hs = []
        for module in self.input_blocks:
            h = module(h, t_emb, low_emb, None)
            hs.append(h)
        h = self.middle_block(h, t_emb, None, high_emb)

        latent_feats = [h]
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, t_emb, low_emb, None)
            latent_feats.append(h)

        return self.out(h), latent_feats


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16, act='relu'):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False), get_safe_activation(act),  # [FIX]
            nn.Linear(channels // reduction, channels, bias=True), nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)


class DetectHead(nn.Module):
    def __init__(self, in_channels_list, base_chs, num_classes=3, dropout=0.0, act='relu', **kwargs):
        super().__init__()
        self.in_channels_list = in_channels_list
        self.se_blocks = nn.ModuleList([SEBlock(ch, act=act) for ch in in_channels_list])
        self.mlp = nn.Sequential(
            nn.Linear(sum(in_channels_list), base_chs), nn.ReLU(inplace=False), nn.Dropout(dropout),  # [FIX]
            nn.Linear(base_chs, num_classes)
        )

    def forward(self, inputs):
        pooled = [torch.flatten(torch.mean(block(x), dim=[2, 3]), 1) for block, x in zip(self.se_blocks, inputs)]
        return self.mlp(torch.cat(pooled, dim=1))


class DiRMA(nn.Module):
    def __init__(self, image_size, init_ch, unet_base_chs, out_chs, unet_ch_mult,
                 high_in_chs, attn_resolution, num_res_block, num_attn_heads,
                 num_attn_head_chs, num_heads_upsample, conv_resample, use_fp16, use_scale_shift_norm,
                 use_resblock_updown, use_new_attn_order,
                 detect_base_chs, num_classes, num_detect_head, dropout, norm, act,
                 ablation_mode='D', low_in_chs=80, pretrained_path=None, **kwargs):
        super().__init__()
        self.ablation_mode = ablation_mode
        self.use_global = True
        self.use_local = True

        if ablation_mode == 'E':
            self.loc_extract = get_deep_efficientnet(in_channels=3, pretrained=True)
            self.glo_extract = ShallowResNet(pretrained_path)
        else:
            if ablation_mode in ['B', 'C', 'D', 'F']:
                self.glo_extract = ResNet50FiLM(num_classes=num_classes, use_extract=True)
                if pretrained_path: self.glo_extract.load_pretrained(pretrained_path)
            if ablation_mode in ['C', 'D', 'F']:
                self.loc_extract = get_shallow_efficientnet(in_channels=3, pretrained=True, truncate_at=4)

        self.backbone = Unet(
            image_size, num_classes, init_ch, unet_base_chs, out_chs,
            low_in_chs, high_in_chs,
            num_res_block, attn_resolution, dropout, unet_ch_mult, num_attn_heads,
            num_attn_head_chs, num_heads_upsample, norm='gn', act=act,
            conv_resample=conv_resample, use_fp16=use_fp16,
            use_scale_shift_norm=use_scale_shift_norm,
            use_resblock_updown=use_resblock_updown, use_new_attn_order=use_new_attn_order
        )

        expected_channels = [unet_base_chs * m for m in [1, 2, 4]]
        if ablation_mode == 'F':
            expected_channels = [expected_channels[-1]]

        self.output = DetectHead(expected_channels, detect_base_chs, num_classes, dropout, act)

    def set_backbone_trainable(self, trainable=True):
        if hasattr(self, 'glo_extract') and self.glo_extract is not None:
            if hasattr(self.glo_extract, 'set_trainable'):
                self.glo_extract.set_trainable(trainable)
            else:
                for p in self.glo_extract.parameters():
                    p.requires_grad = trainable
        if hasattr(self, 'loc_extract') and self.loc_extract is not None:
            for p in self.loc_extract.parameters():
                p.requires_grad = trainable

    def forward(self, x, t_idx, rois):
        B = x.shape[0]
        device = x.device

        if self.ablation_mode == 'E':
            high_semantic = self.loc_extract(rois)
            low_semantic = self.glo_extract(x)
            low_semantic = F.adaptive_avg_pool2d(low_semantic, 1).flatten(1)

        elif self.ablation_mode == 'A':
            high_semantic = torch.zeros(B, self.backbone.high_mlp[0].in_features, device=device)
            low_semantic = torch.zeros(B, self.backbone.low_mlp[0].in_features, device=device)

        else:
            if self.ablation_mode == 'B':
                high_semantic = self.glo_extract(x, t_idx)
                low_semantic = torch.zeros(B, self.backbone.low_mlp[0].in_features, device=device)
            else:
                high_semantic = self.glo_extract(x, t_idx)
                low_raw = self.loc_extract(rois)
                low_semantic = F.adaptive_avg_pool2d(low_raw, 1).flatten(1)

        pred, latent_feats = self.backbone(x, t_idx, low_semantic, high_semantic)

        all_feats = latent_feats
        target_channels = self.output.in_channels_list
        selected_feats = []
        for tgt in target_channels:
            for feat in all_feats:
                if feat.shape[1] == tgt:
                    selected_feats.append(feat)
                    break
            else:
                selected_feats.append(all_feats[-1])

        if self.ablation_mode == 'F':
            selected_feats = selected_feats[:1]

        logits = self.output(selected_feats)
        return logits, pred