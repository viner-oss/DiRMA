import math
import torch
import torch.nn as nn
import logging

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim

    def forward(self, t_idx: torch.Tensor):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t_idx.device) * -emb)
        x = t_idx[:, None].float() * emb[None, :]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class BottleneckFiLM(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        out_channels = planes * self.expansion
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x, film_params=None):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # FiLM Modulation
        if film_params is not None:
            scale, shift = film_params
            # Ensure dimensions match for broadcasting
            if scale.dim() == 2: scale = scale.unsqueeze(-1).unsqueeze(-1)
            if shift.dim() == 2: shift = shift.unsqueeze(-1).unsqueeze(-1)
            out = out * (1.0 + scale) + shift

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ==============================================================================
# 2. ResNet50 with FiLM (GloExtractor)
# ==============================================================================
class ResNet50FiLM(nn.Module):
    def __init__(self, num_classes, time_embed_dim=256, zero_init_residual=False, use_extract: bool = False):
        super().__init__()
        self.use_extract = use_extract
        self.inplanes = 64
        self.time_embed_dim = time_embed_dim

        # Input Stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Time Embedding
        self.pos_emb = SinusoidalPosEmb(dim=time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim),
            nn.SiLU()
        )

        # Layers with FiLM
        self.film_projs = nn.ModuleList()
        self.layer1 = self._make_layer(planes=64, blocks=3, stride=1)
        self.layer2 = self._make_layer(planes=128, blocks=4, stride=2)
        self.layer3 = self._make_layer(planes=256, blocks=6, stride=2)
        self.layer4 = self._make_layer(planes=512, blocks=3, stride=2)

        # Output Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BottleneckFiLM.expansion, num_classes)

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BottleneckFiLM):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        out_channels = planes * BottleneckFiLM.expansion
        if stride != 1 or self.inplanes != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = []
        layers.append(BottleneckFiLM(self.inplanes, planes, stride, downsample))
        self.film_projs.append(nn.Linear(self.time_embed_dim, 2 * out_channels))  # Scale & Shift

        self.inplanes = out_channels
        for _ in range(1, blocks):
            layers.append(BottleneckFiLM(self.inplanes, planes))
            self.film_projs.append(nn.Linear(self.time_embed_dim, 2 * out_channels))

        return nn.Sequential(*layers)

    def load_pretrained(self, path):
        if not path: return
        logger = logging.getLogger(__name__)
        try:
            checkpoint = torch.load(path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # Filter incompatible keys (FC layer, etc.)
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()
                          if 'fc' not in k and 'classifier' not in k}

            # Strict=False to ignore missing time_mlp/film_projs
            msg = self.load_state_dict(state_dict, strict=False)
            logger.info(f"[ResNetFiLM] Loaded pretrained weights from {path}")
            logger.info(f"Missing keys (Expected for new modules): {len(msg.missing_keys)}")
        except Exception as e:
            logger.warning(f"[ResNetFiLM] Failed to load weights: {e}")

    def set_trainable(self, trainable=True):
        """ Control freezing: Conv layers frozen? FiLM layers always active. """
        for param in self.parameters():
            param.requires_grad = trainable

        # Always train adaptation layers
        modules_to_train = [self.time_mlp, self.film_projs, self.pos_emb]
        if not self.use_extract:
            modules_to_train.append(self.fc)

        for module in modules_to_train:
            for param in module.parameters():
                param.requires_grad = True

    def forward(self, x, t):
        """ Standard forward pass (Deep Global Feature) """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        te = self.pos_emb(t)
        time_emb = self.time_mlp(te)

        film_idx = 0

        def run_layer(layer_seq, x, f_idx):
            for block in layer_seq:
                film_proj = self.film_projs[f_idx]
                film_raw = film_proj(time_emb)
                C = film_raw.shape[1] // 2
                scale, shift = film_raw[:, :C], film_raw[:, C:]
                x = block(x, film_params=(scale, shift))
                f_idx += 1
            return x, f_idx

        x, film_idx = run_layer(self.layer1, x, film_idx)
        x, film_idx = run_layer(self.layer2, x, film_idx)
        x, film_idx = run_layer(self.layer3, x, film_idx)
        x, film_idx = run_layer(self.layer4, x, film_idx)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if self.use_extract: return x
        return self.fc(x)

    def forward_shallow(self, x, t):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        te = self.pos_emb(t)
        time_emb = self.time_mlp(te)

        film_idx = 0

        def run_layer(layer_seq, x, f_idx):
            for block in layer_seq:
                film_proj = self.film_projs[f_idx]
                film_raw = film_proj(time_emb)
                C = film_raw.shape[1] // 2
                scale, shift = film_raw[:, :C], film_raw[:, C:]
                x = block(x, film_params=(scale, shift))
                f_idx += 1
            return x, f_idx

        x, film_idx = run_layer(self.layer1, x, film_idx)
        x, film_idx = run_layer(self.layer2, x, film_idx)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x