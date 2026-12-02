"""U-Net with a ResNet-34 encoder and optional fixed detail filters."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34

from forensic_features import FEATURE_CHANNELS, processing_traces

VARIANTS = ("rgb", "gaussian", "ma")
DIFFUSION_VARIANTS = {"segformer-rgb": 0, "segformer-vae": 1, "segformer-diffusion": 2}
SEGFORMER_MA_VARIANT = "segformer-ma"
SEGFORMER_CHECKPOINT = "nvidia/segformer-b0-finetuned-ade-512-512"
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def gaussian_residual_kernel(sigma=1.0):
    positions = torch.arange(-2, 3, dtype=torch.float32)
    weights = torch.exp(-positions.square() / (2 * sigma ** 2))
    weights /= weights.sum()
    residual = -torch.outer(weights, weights)
    residual[2, 2] += 1
    return residual[None, None]


def ma_filter_kernels():
    """30 normalized SRM kernels from SDAIE, centered in 5x5 windows.

    Zhong et al., TPAMI 2026, Fig. 2 and the authors' reference coefficients:
    https://github.com/Ekko-zn/SDAIE/blob/main/Classifier/srm_filter_kernel.py
    """
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1))
    filters = []
    for dy, dx in directions:
        kernel = torch.zeros(5, 5)
        kernel[2, 2] = -1
        kernel[2 + dy, 2 + dx] = 1
        filters.append(kernel)
    for dy, dx in directions[:4]:
        kernel = torch.zeros(5, 5)
        kernel[2, 2] = -1
        kernel[2 + dy, 2 + dx] = kernel[2 - dy, 2 - dx] = 0.5
        filters.append(kernel)
    for dy, dx in ((1, 1), (1, 0), (1, -1), (0, -1),
                   (-1, -1), (-1, 0), (-1, 1), (0, 1)):
        kernel = torch.zeros(5, 5)
        for distance, value in ((-2, -1), (-1, 3), (0, -3), (1, 1)):
            kernel[2 + distance * dy, 2 + distance * dx] = value / 3
        filters.append(kernel)
    square3 = F.pad(torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1.]]) / 4,
                    (1, 1, 1, 1))
    square5 = torch.tensor([
        [-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1.],
    ]) / 12
    for square in (square3, square5):
        edge = square.clone()
        edge[3:] = 0
        filters.extend(torch.rot90(edge, k, (0, 1)) for k in (0, 3, 2, 1))
    filters.extend((square3, square5))
    return torch.stack(filters)[:, None]


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecodeBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(in_channels + skip_channels, out_channels),
            conv_block(out_channels, out_channels),
        )

    def forward(self, features, skip):
        upsampled = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
        return self.layers(torch.cat((upsampled, skip), dim=1))


class UNetResNet34(nn.Module):
    def __init__(self, variant, pretrained=False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.encoder = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        del self.encoder.fc, self.encoder.avgpool
        self.decode4 = DecodeBlock(512, 256, 256)
        self.decode3 = DecodeBlock(256, 128, 128)
        self.decode2 = DecodeBlock(128, 64, 64)
        self.decode1 = DecodeBlock(64, 64, 32)
        self.decode0 = conv_block(32, 16)
        self.classify = nn.Conv2d(16, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

        self.detail_stem = None
        if variant != "rgb":
            kernels = gaussian_residual_kernel() if variant == "gaussian" else ma_filter_kernels()
            self.register_buffer("detail_kernels", kernels.repeat(3, 1, 1, 1))
            self.detail_stem = nn.Conv2d(kernels.shape[0] * 3, 64, 3, stride=2,
                                         padding=1, bias=False)
            # Start all three runs from the same RGB function and learn the detail contribution.
            nn.init.zeros_(self.detail_stem.weight)

    def forward(self, image):
        image = image.to(dtype=torch.float32).mul_(1 / 255) if image.dtype == torch.uint8 else image
        encoder = self.encoder
        stem = encoder.conv1((image - self.mean) / self.std)
        if self.detail_stem is not None:
            # Compute signed residuals in FP32 before handing them to the AMP-enabled stem.
            with torch.autocast(device_type=image.device.type, enabled=False):
                padded = F.pad(image, (2, 2, 2, 2), mode="reflect")
                detail = F.conv2d(padded, self.detail_kernels, groups=3)
            stem = stem + self.detail_stem(detail / self.std.mean())
        level1 = encoder.relu(encoder.bn1(stem))
        level2 = encoder.layer1(encoder.maxpool(level1))
        level3 = encoder.layer2(level2)
        level4 = encoder.layer3(level3)
        bottom = encoder.layer4(level4)
        decoded = self.decode4(bottom, level4)
        decoded = self.decode3(decoded, level3)
        decoded = self.decode2(decoded, level2)
        decoded = self.decode1(decoded, level1)
        decoded = F.interpolate(decoded, size=image.shape[-2:], mode="nearest")
        return self.classify(self.decode0(decoded))


class MaPatchProjection(nn.Module):
    """Add a trainable high-pass branch to the first overlapping patch projection."""

    def __init__(self, rgb_projection, forensic=False, jpeg=False, vae=False):
        super().__init__()
        self.rgb = rgb_projection
        kernels = ma_filter_kernels()
        self.register_buffer("kernels", kernels.repeat(3, 1, 1, 1))
        self.detail = nn.Conv2d(
            self.kernels.shape[0], rgb_projection.out_channels, kernel_size=3,
            stride=rgb_projection.stride, padding=1, bias=False,
        )
        nn.init.zeros_(self.detail.weight)
        self.vae = None
        if vae:
            self.vae = nn.Conv2d(1, rgb_projection.out_channels, 3,
                                 stride=rgb_projection.stride, padding=1, bias=False)
            nn.init.zeros_(self.vae.weight)
        self.forensic = None
        if forensic:
            self.register_buffer("mean", torch.tensor(RGB_MEAN)[None, :, None, None],
                                 persistent=False)
            self.register_buffer("std", torch.tensor(RGB_STD)[None, :, None, None],
                                 persistent=False)
            self.forensic = nn.Sequential(
                nn.Conv2d(FEATURE_CHANNELS, 24, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(24, rgb_projection.out_channels, 1),
            )
            nn.init.zeros_(self.forensic[-1].weight)
            nn.init.zeros_(self.forensic[-1].bias)
        # JPEG quantization-consistency maps (jpeg_maps.py), set per call by BinarySegFormer.
        self.jpeg = None
        self.jpeg_input = None
        if jpeg:
            from jpeg_maps import CHANNELS as JPEG_CHANNELS
            self.jpeg = nn.Sequential(
                nn.Conv2d(JPEG_CHANNELS, 32, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, rgb_projection.out_channels, 1),
            )
            nn.init.zeros_(self.jpeg[-1].weight)
            nn.init.zeros_(self.jpeg[-1].bias)

    def forward(self, pixels):
        rgb = pixels[:, :3] if self.vae is not None else pixels
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = F.conv2d(F.pad(rgb.float(), (2, 2, 2, 2), mode="reflect"),
                                 self.kernels, groups=3)
        projected = self.rgb(rgb) + self.detail(residuals)
        if self.vae is not None:
            projected = projected + self.vae(pixels[:, 3:4])
        if self.forensic is not None:
            traces = self.forensic(processing_traces(rgb * self.std + self.mean))
            projected = projected + F.interpolate(
                traces, size=projected.shape[-2:], mode="bilinear", align_corners=False
            )
        if self.jpeg is not None:
            if self.jpeg_input is None:
                raise ValueError("This model needs JPEG consistency maps")
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                maps = self.jpeg_input.float() / 255
                # consistency centered at 0 (128 = no evidence); texture, reliability in [0, 1]
                maps = torch.cat((2 * maps[:, :1] - 1, maps[:, 1:]), dim=1)
                maps = F.adaptive_avg_pool2d(maps, projected.shape[-2:])
            projected = projected + self.jpeg(maps)
        return projected


def norm_conv(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class FullResolutionHead(nn.Module):
    """Refine the stride-4 SegFormer prediction with features at native pixel spacing.

    The last layer starts at zero, so a new model begins with the plain SegFormer output.
    """

    def __init__(self, decoder_channels):
        super().__init__()
        self.stride1 = norm_conv(3, 16)
        self.stride2 = norm_conv(16, 32, stride=2)
        self.stride4 = norm_conv(32, 48, stride=2)
        self.reduce = nn.Conv2d(decoder_channels, 48, 1)
        self.fuse4 = norm_conv(96, 48)
        self.fuse2 = norm_conv(48 + 32, 32)
        self.fuse1 = norm_conv(32 + 16, 16)
        self.delta = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, rgb, decoded, coarse_logits):
        level1 = self.stride1(rgb)
        level2 = self.stride2(level1)
        level4 = self.stride4(level2)
        decoded = F.interpolate(self.reduce(decoded), size=level4.shape[-2:], mode="bilinear",
                                align_corners=False)
        x = self.fuse4(torch.cat((decoded, level4), dim=1))
        x = F.interpolate(x, size=level2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse2(torch.cat((x, level2), dim=1))
        x = F.interpolate(x, size=level1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse1(torch.cat((x, level1), dim=1))
        coarse = F.interpolate(coarse_logits.float(), size=rgb.shape[-2:], mode="bilinear",
                               align_corners=False)
        return coarse + self.delta(x).float()


class WideFullResolutionHead(nn.Module):
    """A wider native-resolution refinement head.

    Unlike FullResolutionHead it also sees the 30 Ma high-pass residuals per RGB channel
    at full resolution and the stride-4 features of the first encoder stage. The last
    layer starts at zero, so a new model begins with the plain SegFormer output.
    """

    def __init__(self, decoder_channels, stage1_channels):
        super().__init__()
        self.register_buffer("kernels", ma_filter_kernels().repeat(3, 1, 1, 1))
        self.stride1 = norm_conv(3 + self.kernels.shape[0], 32)
        self.stride2 = norm_conv(32, 64, stride=2)
        self.stride4 = norm_conv(64, 96, stride=2)
        self.reduce = nn.Conv2d(decoder_channels + stage1_channels, 96, 1)
        self.fuse4 = norm_conv(192, 96)
        self.fuse2 = norm_conv(96 + 64, 64)
        self.fuse1 = norm_conv(64 + 32, 32)
        self.delta = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, rgb, decoded, coarse_logits, stage1):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = F.conv2d(F.pad(rgb.float(), (2, 2, 2, 2), mode="reflect"),
                                 self.kernels, groups=3)
        level1 = self.stride1(torch.cat((rgb, residuals), dim=1))
        level2 = self.stride2(level1)
        level4 = self.stride4(level2)
        encoder = torch.cat((decoded, stage1.to(decoded.dtype)), dim=1)
        x = F.interpolate(self.reduce(encoder), size=level4.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.fuse4(torch.cat((x, level4), dim=1))
        x = F.interpolate(x, size=level2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse2(torch.cat((x, level2), dim=1))
        x = F.interpolate(x, size=level1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse1(torch.cat((x, level1), dim=1))
        coarse = F.interpolate(coarse_logits.float(), size=rgb.shape[-2:], mode="bilinear",
                               align_corners=False)
        return coarse + self.delta(x).float()


class SceneContext(nn.Module):
    """Inject features of a downscaled whole image into the deepest tile features.

    The shared encoder sees the whole frame as a thumbnail. RoI alignment takes the
    region under the tile, and a global average adds scene-level evidence. The output
    layer starts at zero.
    """

    def __init__(self, channels):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, tile_features, scene_features, boxes, scene_size):
        from torchvision.ops import roi_align

        indexed = torch.cat((torch.arange(len(boxes), device=boxes.device,
                                          dtype=boxes.dtype)[:, None], boxes), dim=1)
        scale = scene_features.shape[-1] / scene_size
        local = roi_align(scene_features.float(), indexed.float(), tile_features.shape[-2:],
                          spatial_scale=scale, sampling_ratio=2, aligned=True)
        pooled = scene_features.float().mean(dim=(2, 3), keepdim=True).expand_as(local)
        update = self.fuse(torch.cat((tile_features, local.to(tile_features.dtype),
                                      pooled.to(tile_features.dtype)), dim=1))
        return tile_features + update


class FoundationFeatures(nn.Module):
    """Frozen DINOv2 patch features of the tile, added to SegFormer stages 3 and 4.

    The tile is resized to `size` (a multiple of the patch size) for the frozen model.
    Each injection ends in a zero-initialized convolution.
    """

    def __init__(self, name, stage_channels, size=518):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(name)
        self.backbone.requires_grad_(False)
        config = self.backbone.config
        hidden = config.hidden_size
        self.patch = config.patch_size
        # 518 for DINOv2 (patch 14), 512 for DINOv3 (patch 16).
        self.size = size // self.patch * self.patch
        # Skip the class token and any register tokens (DINOv3 has four).
        self.prefix = 1 + getattr(config, "num_register_tokens", 0)
        self.inject = nn.ModuleList()
        for channels in stage_channels:
            layer = nn.Sequential(nn.Conv2d(hidden + channels, channels, 1, bias=False),
                                  nn.GroupNorm(8, channels), nn.GELU(),
                                  nn.Conv2d(channels, channels, 3, padding=1))
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)
            self.inject.append(layer)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, rgb):
        resized = F.interpolate(rgb, size=(self.size, self.size), mode="bilinear",
                                align_corners=False, antialias=True)
        with torch.no_grad():
            tokens = self.backbone(pixel_values=resized).last_hidden_state[:, self.prefix:]
        grid = self.size // self.patch
        if tokens.shape[1] != grid * grid:
            raise ValueError(f"Expected {grid * grid} patch tokens, got {tokens.shape[1]}")
        return tokens.transpose(1, 2).reshape(len(rgb), -1, grid, grid)

    def forward(self, rgb, states, stages):
        features = self.features(rgb)
        for layer, stage in zip(self.inject, stages):
            state = states[stage]
            resized = F.interpolate(features, size=state.shape[-2:], mode="bilinear",
                                    align_corners=False).to(state.dtype)
            states[stage] = state + layer(torch.cat((state, resized), dim=1))
        return states


def decode_head_features(head, states, fuse_scale=1.0):
    """SegFormer's all-MLP decoder up to its classifier, as in transformers 4.57.

    `fuse_scale` multiplies the input of the bias-free 1x1 fuse convolution. Batch norm
    follows it, so the function is unchanged while FP16 headroom grows by 1/fuse_scale.
    """
    batch_size = states[-1].shape[0]
    target = states[0].shape[2:]
    projected = []
    for state, mlp in zip(states, head.linear_c):
        height, width = state.shape[2:]
        state = mlp(state).permute(0, 2, 1).reshape(batch_size, -1, height, width)
        projected.append(F.interpolate(state, size=target, mode="bilinear", align_corners=False))
    fused = torch.cat(projected[::-1], dim=1)
    hidden = head.linear_fuse(fused * fuse_scale if fuse_scale != 1 else fused)
    return head.dropout(head.activation(head.batch_norm(hidden)))


class BinarySegFormer(nn.Module):
    def __init__(self, feature_channels, checkpoint=None, config=None, use_ma=False,
                 forensic=False, detail_head=False, context_size=0, foundation=None,
                 fuse_scale=1.0, detail_head_wide=False, jpeg=False, vae=False):
        super().__init__()
        self.fuse_scale = fuse_scale
        self.jpeg = jpeg
        self.vae = vae
        if vae and (not use_ma or context_size):
            raise ValueError("Native VAE maps require SegFormer + Ma without scene context")
        if jpeg and (not use_ma or context_size):
            raise ValueError("JPEG maps are implemented for SegFormer + Ma without scene context")
        if detail_head_wide and not detail_head:
            raise ValueError("detail_head_wide requires detail_head")
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if checkpoint is None:
            architecture = SegformerConfig.from_dict(config) if config else SegformerConfig(num_labels=1)
            self.network = SegformerForSemanticSegmentation(architecture)
        else:
            self.network = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, num_labels=1, ignore_mismatched_sizes=True, use_safetensors=True
            )
        if use_ma and feature_channels:
            raise ValueError("The Ma variant takes RGB only")
        if use_ma:
            embedding = self.network.segformer.encoder.patch_embeddings[0]
            embedding.proj = MaPatchProjection(embedding.proj, forensic, jpeg, vae)
        elif feature_channels:
            embedding = self.network.segformer.encoder.patch_embeddings[0]
            rgb = embedding.proj
            projection = nn.Conv2d(
                3 + feature_channels, rgb.out_channels, rgb.kernel_size,
                stride=rgb.stride, padding=rgb.padding, bias=rgb.bias is not None,
            )
            with torch.no_grad():
                projection.weight[:, :3].copy_(rgb.weight)
                projection.weight[:, 3:].zero_()
                if rgb.bias is not None:
                    projection.bias.copy_(rgb.bias)
            embedding.proj = projection
        self.register_buffer("mean", torch.tensor(RGB_MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(RGB_STD)[None, :, None, None])
        if (detail_head or context_size or foundation) and (feature_channels or not use_ma):
            raise ValueError("The full-resolution head and scene context extend SegFormer + Ma")
        if context_size % 32:
            raise ValueError("The scene thumbnail size must be a multiple of 32")
        self.context_size = context_size
        architecture = self.network.config
        self.detail_head_wide = detail_head_wide
        if detail_head_wide:
            self.detail_head = WideFullResolutionHead(architecture.decoder_hidden_size,
                                                      architecture.hidden_sizes[0])
        else:
            self.detail_head = FullResolutionHead(architecture.decoder_hidden_size) if detail_head else None
        self.context = SceneContext(architecture.hidden_sizes[-1]) if context_size else None
        if fuse_scale != 1:
            # Variance scales by fuse_scale^2; scaling eps too keeps the decoder exactly equal.
            self.network.decode_head.batch_norm.eps *= fuse_scale ** 2
        self.foundation_stages = (2, 3)
        self.foundation = None
        if foundation:
            channels = [architecture.hidden_sizes[stage] for stage in self.foundation_stages]
            self.foundation = FoundationFeatures(foundation, channels)

    def enable_encoder_checkpointing(self):
        """Recompute each MiT block in the backward pass instead of storing activations."""
        from torch.utils.checkpoint import checkpoint

        def wrap(forward):
            def checkpointed(*args, **kwargs):
                if not torch.is_grad_enabled():
                    return forward(*args, **kwargs)
                return checkpoint(forward, *args, use_reentrant=False, **kwargs)
            return checkpointed

        for stage in self.network.segformer.encoder.block:
            for layer in stage:
                layer.forward = wrap(layer.forward)

    def normalize(self, inputs):
        rgb = inputs[:, :3].float()
        if inputs.dtype == torch.uint8:
            rgb = rgb / 255
        return (rgb - self.mean) / self.std

    def encode_context(self, scene):
        """Deepest encoder features of whole-image thumbnails, reusable across tiles."""
        return self.network.segformer(pixel_values=self.normalize(scene),
                                      output_hidden_states=True).hidden_states[-1]

    def forward(self, inputs, scene=None, boxes=None, scene_features=None):
        if self.jpeg:
            from jpeg_maps import CHANNELS as JPEG_CHANNELS
            projection = self.network.segformer.encoder.patch_embeddings[0].proj
            projection.jpeg_input = inputs[:, 3:3 + JPEG_CHANNELS]
            inputs = torch.cat((inputs[:, :3], inputs[:, 3 + JPEG_CHANNELS:]), dim=1)
            try:
                return self._forward(inputs, scene, boxes, scene_features)
            finally:
                projection.jpeg_input = None
        return self._forward(inputs, scene, boxes, scene_features)

    def _forward(self, inputs, scene=None, boxes=None, scene_features=None):
        rgb = self.normalize(inputs)
        pixels = rgb
        if self.vae:
            if inputs.size(1) != 4 or inputs.dtype != torch.uint8:
                raise ValueError("Native VAE input must contain uint8 RGB and one uint8 error map")
            pixels = torch.cat((rgb, inputs[:, 3:4].float() * (8 / 255)), dim=1)
        if self.detail_head is None and self.context is None and self.foundation is None:
            if not self.vae and inputs.size(1) > 3:
                pixels = torch.cat((rgb, inputs[:, 3:]), dim=1)
            logits = self.network(pixel_values=pixels).logits
            return F.interpolate(logits.float(), size=inputs.shape[-2:], mode="bilinear",
                                 align_corners=False)

        states = list(self.network.segformer(pixel_values=pixels, output_hidden_states=True).hidden_states)
        if self.context is not None:
            if boxes is None or (scene is None and scene_features is None):
                raise ValueError("This model needs the whole-image thumbnail and tile boxes")
            if scene_features is None:
                scene_features = self.encode_context(scene)
            states[-1] = self.context(states[-1], scene_features, boxes, self.context_size)
        if self.foundation is not None:
            states = self.foundation(rgb, states, self.foundation_stages)
        head = self.network.decode_head
        decoded = decode_head_features(head, states, self.fuse_scale)
        coarse = head.classifier(decoded)
        if self.detail_head is None:
            return F.interpolate(coarse.float(), size=inputs.shape[-2:], mode="bilinear",
                                 align_corners=False)
        if self.detail_head_wide:
            return self.detail_head(rgb, decoded, coarse, states[0])
        return self.detail_head(rgb, decoded, coarse)
