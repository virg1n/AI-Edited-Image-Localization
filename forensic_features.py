"""Native-resolution traces of local smoothing, noise and 8-pixel blocking."""

import torch
from torch.nn import functional as F


FEATURE_CHANNELS = 10


def processing_traces(rgb):
    """Return local measurements on an 8-pixel grid for RGB in [0, 1]."""
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        rgb = rgb.float()
        gray = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:]
        smooth3 = F.avg_pool2d(gray, 3, stride=1, padding=1, count_include_pad=False)
        smooth7 = F.avg_pool2d(gray, 7, stride=1, padding=3, count_include_pad=False)
        dx = F.pad((gray[..., 1:] - gray[..., :-1]).abs(), (1, 0, 0, 0), mode="replicate")
        dy = F.pad((gray[..., 1:, :] - gray[..., :-1, :]).abs(), (0, 0, 1, 0), mode="replicate")
        # Compare phases so the input crop need not start on the original JPEG grid.
        x_phases = F.avg_pool2d(dx, (8, 1), stride=(8, 1)).unfold(-1, 8, 8)
        y_phases = F.avg_pool2d(dy, (1, 8), stride=(1, 8)).unfold(-2, 8, 8)
        blocking = []
        for phases in (x_phases, y_phases):
            phases = F.avg_pool2d(phases.squeeze(1).permute(0, 3, 1, 2), 5, stride=1,
                                  padding=2, count_include_pad=False)
            blocking.append(torch.log1p(
                (phases.amax(dim=1, keepdim=True) - phases.mean(dim=1, keepdim=True))
                / (phases.mean(dim=1, keepdim=True) + 0.004)
            ))
        chroma = rgb[:, :1] - rgb[:, 2:3]
        residuals = torch.cat(((gray - smooth3).abs(), (smooth3 - smooth7).abs(),
                               dx, dy, (chroma - F.avg_pool2d(
                                   chroma, 3, stride=1, padding=1, count_include_pad=False
                               )).abs()), dim=1)
        energies = torch.log1p(64 * F.avg_pool2d(residuals, 8))
        # Include the deviation from the tile's own noise, detail and chroma levels.
        relative = energies[:, (0, 1, 4)] - energies[:, (0, 1, 4)].mean(
            dim=(2, 3), keepdim=True
        )
        return torch.cat((energies, relative, *blocking), dim=1)


def within_tile_ranking(logits, masks):
    """Rank fully edited patches above untouched patches from the same crop."""
    scores = F.avg_pool2d(logits.float(), 16).flatten(1)
    coverage = F.avg_pool2d(masks.float(), 16).flatten(1)
    positive = coverage >= 0.95
    negative = coverage == 0
    positive_count = positive.sum(dim=1)
    negative_count = negative.sum(dim=1)
    positive_mean = (scores * positive).sum(dim=1) / positive_count.clamp_min(1)
    negative_mean = (scores * negative).sum(dim=1) / negative_count.clamp_min(1)
    valid = (positive_count > 0) & (negative_count > 0)
    loss = F.softplus(1 - positive_mean + negative_mean)
    return (loss * valid).sum() / valid.sum().clamp_min(1)
