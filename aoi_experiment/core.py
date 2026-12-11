"""Golden statistics, photometry, and the Fixed branch (intensities in 8-bit DN)."""

from dataclasses import dataclass

import cv2
import numpy as np


MAD_SCALE = np.float32(1.4826)


@dataclass(frozen=True)
class Settings:
    center: str = 'median'
    envelope: str = 'quantile'
    sample_count: int = 0
    morph_radius: int = 0
    texture: str = 'golden_std'
    texture_window: int = 7
    texture_gamma: float = 0.3
    local: str = 'offset'
    local_window: int = 41
    gain_limit: float = 0.10
    width: str = 'symmetric'
    statistic: str = 'mad'
    outer: int = 7
    inner: int = 1
    ring_samples: int = 32
    multiscale: bool = False
    fusion: str = 'or'
    closing: bool = False


def box_sum(image, window):
    return cv2.boxFilter(image, cv2.CV_32F, (window, window),
                         normalize=False, borderType=cv2.BORDER_CONSTANT)


def local_mean_std(image, window):
    count = box_sum(np.ones_like(image), window)
    mean = box_sum(image, window) / count
    variance = box_sum(image * image, window) / count - mean * mean
    return mean, np.sqrt(np.maximum(variance, 0))


def photometric_samples(image, reference):
    stride = max(1, int(np.sqrt(image.size / 140_000)))
    source = image[::stride, ::stride].ravel()
    target = reference[::stride, ::stride].ravel()
    valid = (source > 3) & (source < 252) & (target > 3) & (target < 252)
    return source[valid].astype(np.float64), target[valid].astype(np.float64)


def fit_global(image, reference):
    x, y = photometric_samples(image, reference)
    if len(x) < 16:
        return 1.0, float(np.median(reference - image))
    x_mid, y_mid = np.median(x), np.median(y)
    x_scale = np.median(np.abs(x - x_mid))
    y_scale = np.median(np.abs(y - y_mid))
    gain = np.clip(y_scale / max(x_scale, 1), 0.7, 1.3)
    offset = y_mid - gain * x_mid
    for _ in range(8):
        error = y - (gain * x + offset)
        scale = max(0.25, float(MAD_SCALE) * np.median(np.abs(error - np.median(error))))
        weight = np.minimum(1.0, (1.345 * scale) / np.maximum(np.abs(error), 1e-6))
        x_mean, y_mean = np.average(x, weights=weight), np.average(y, weights=weight)
        x_centered = x - x_mean
        denominator = np.sum(weight * x_centered**2)
        if denominator <= 1e-6:
            return 1.0, float(np.median(y - x))
        gain = np.clip(np.sum(weight * x_centered * (y - y_mean)) / denominator, 0.7, 1.3)
        offset = y_mean - gain * x_mean
    return float(gain), float(offset)


def robust_global(image, reference):
    gain, offset = fit_global(image, reference)
    return image.astype(np.float32, copy=False) * gain + offset, gain, offset


def stack_statistics(stack, parameters, include_mean=True):
    """Reduce in row strips. Pixel samples remain in their common coordinate system."""
    _, height, width = stack.shape
    names = ['median', 'sigma', 'quantile_low', 'quantile_high', 'minimum', 'maximum']
    if include_mean:
        names.append('mean')
    maps = {name: np.empty((height, width), np.float32) for name in names}
    gain = np.asarray([pair[0] for pair in parameters], np.float32)[:, None, None]
    offset = np.asarray([pair[1] for pair in parameters], np.float32)[:, None, None]
    for y in range(0, height, 40):
        end = min(y + 40, height)
        values = stack[:, y:end, :] * gain + offset
        sample_count = len(values)
        q_index = np.array([0.05, 0.50, 0.95]) * (sample_count - 1)
        lower, upper = np.floor(q_index).astype(int), np.ceil(q_index).astype(int)
        if include_mean:
            maps['mean'][y:end] = values.mean(axis=0)
        values.partition(sorted(set([0, sample_count - 1, *lower, *upper])), axis=0)
        low, center, high = [
            values[l] + np.float32(position - l) * (values[u] - values[l])
            for l, u, position in zip(lower, upper, q_index)
        ]
        maps['median'][y:end] = center
        maps['quantile_low'][y:end], maps['quantile_high'][y:end] = low, high
        maps['minimum'][y:end], maps['maximum'][y:end] = values[0], values[-1]
        np.subtract(values, center, out=values)
        np.abs(values, out=values)
        maps['sigma'][y:end] = MAD_SCALE * np.median(values, axis=0, overwrite_input=True)
    return maps


def reference_maps(stats, cfg):
    reference = stats[cfg.center]
    if cfg.envelope == 'mad':
        low, high = reference - 2.8 * stats['sigma'], reference + 2.8 * stats['sigma']
    elif cfg.envelope == 'minmax':
        low, high = stats['minimum'], stats['maximum']
    else:
        low, high = stats['quantile_low'], stats['quantile_high']
    if cfg.morph_radius:
        size = 2 * cfg.morph_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        low, high = cv2.erode(low, kernel), cv2.dilate(high, kernel)
    _, texture = local_mean_std(reference, cfg.texture_window)
    gx = cv2.Sobel(reference, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(reference, cv2.CV_32F, 0, 1, scale=0.125)
    return {
        'Reference': reference, 'Reference_Minimum': low, 'Reference_Maximum': high,
        'Sigma_Reference': stats['sigma'], 'W_Reference': high - low,
        'W_Reference_Bright': np.maximum(high - reference, 0),
        'W_Reference_Dark': np.maximum(reference - low, 0),
        'Texture_Scale': texture, 'Gradient_Magnitude': np.hypot(gx, gy),
        'Gradient_Orientation': np.mod(np.arctan2(gy, gx), np.float32(np.pi)),
        'Reference_Zone': np.full(reference.shape, 255, np.uint8),
    }


def fixed_contrast(image, low, high):
    return np.maximum(image - high, 0) + np.minimum(image - low, 0)


def fixed_maps(inspection, model, cfg, highpass_texture=None):
    texture = model['Texture_Scale']
    if cfg.texture == 'inspection_std':
        _, texture = local_mean_std(inspection, cfg.texture_window)
    elif cfg.texture == 'golden_highpass_mad':
        texture = highpass_texture
    midpoint = np.median(texture)
    weight = np.clip((midpoint + 1) / (texture + 1), 0.5, 2.0) ** cfg.texture_gamma
    contrast = fixed_contrast(inspection, model['Reference_Minimum'], model['Reference_Maximum'])
    return {'Fixed_Contrast': contrast, 'Fixed_Sensitivity': weight,
            'Fixed_Texture_Scale': texture, 'Fixed_Score': np.abs(contrast) * weight}
