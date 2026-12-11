"""Masked local photometry and annular background statistics."""

import numpy as np

from .core import MAD_SCALE, box_sum, local_mean_std


def local_photometry(inspection, reference, cfg):
    residual = inspection - reference
    gain = np.ones_like(residual)
    offset = np.zeros_like(residual)
    if cfg.local == 'global':
        return residual, gain, offset, residual

    window = cfg.local_window
    count = box_sum(gain, window)
    # Winsorize around a robust image-wide seed, then refine the smooth local field
    # with Huber-style weights for each sample's residual against that field.
    sample = residual[::5, ::5]
    seed = np.median(sample)
    cutoff = max(3.0, 2.5 * MAD_SCALE * np.median(np.abs(sample - seed)))
    offset = box_sum(np.clip(residual, seed - cutoff, seed + cutoff), window) / count
    for _ in range(2):
        weight = np.minimum(1.0, cutoff / np.maximum(np.abs(residual - offset), 1e-6))
        support = box_sum(weight, window)
        offset = box_sum(weight * residual, window) / np.maximum(support, 1e-6)
    offset = np.clip(offset, -24, 24)

    if cfg.local == 'gain_offset':
        mean_r = box_sum(weight * reference, window) / support
        mean_i = box_sum(weight * inspection, window) / support
        var_r = np.maximum(box_sum(weight * reference**2, window) / support - mean_r**2, 0)
        var_i = np.maximum(box_sum(weight * inspection**2, window) / support - mean_i**2, 0)
        cov = box_sum(weight * reference * inspection, window) / support - mean_r * mean_i
        eligible = (support >= 0.5 * count) & (var_r >= 16) & (cov > 0)
        correlation_squared = cov**2 / np.maximum(var_r * var_i, 1)
        eligible &= correlation_squared >= 0.5
        raw_gain = np.clip((cov + 50) / (var_r + 50),
                           1 - cfg.gain_limit, 1 + cfg.gain_limit)
        eligible_float = eligible.astype(np.float32)
        smooth_support = np.maximum(box_sum(eligible_float, 7), 1)
        gain = np.where(eligible, box_sum(eligible_float * raw_gain, 7) / smooth_support, 1)
        gain_offset = np.clip(mean_i - gain * mean_r, -24, 24)
        offset = np.where(eligible, gain_offset, offset)
    return residual, gain, offset, inspection - (gain * reference + offset)


def adaptive_contrast(corrected, model, mode):
    if mode == 'asymmetric':
        width = np.where(corrected >= 0, model['W_Reference_Bright'], model['W_Reference_Dark'])
    elif mode == 'sigma_gradient':
        width = 2.8 * model['Sigma_Reference'] + 0.30 * model['Gradient_Magnitude']
    else:
        width = model['W_Reference']
    denominator = 1.5 + 0.08 * np.clip(width, 0, 120)
    return corrected / denominator


def ring_offsets(outer, inner, limit):
    if not -1 <= inner < outer:
        raise ValueError('inner radius must be smaller than outer radius')
    pairs = [(dy, dx) for dy in range(-outer, outer + 1)
             for dx in range(-outer, outer + 1) if max(abs(dy), abs(dx)) > inner]
    if limit and len(pairs) > limit:
        # Stratify by Chebyshev radius and angle, retaining opposite offsets in pairs.
        half = sorted((dy, dx) for dy, dx in pairs if dy > 0 or (dy == 0 and dx > 0))
        half.sort(key=lambda p: (max(abs(p[0]), abs(p[1])), np.arctan2(*p)))
        steps = (np.arange(limit // 2) + 0.5) * len(half) / (limit // 2)
        selected = [half[index] for index in steps.astype(int)]
        pairs = selected + [(-dy, -dx) for dy, dx in selected]
    return np.asarray(pairs, dtype=np.intp).T


def annular_std(image, outer, inner):
    def ring_sum(values):
        result = box_sum(values, 2 * outer + 1)
        return result - box_sum(values, 2 * inner + 1) if inner >= 0 else result

    support = ring_sum(np.ones_like(image))
    mean = ring_sum(image) / np.maximum(support, 1)
    deviation = np.sqrt(np.maximum(ring_sum(image**2) / np.maximum(support, 1) - mean**2, 0))
    return mean, deviation, support


def row_median(values, count):
    """NaNs sort to the tail and are excluded by selecting only valid ranks."""
    ordered = np.sort(values, axis=-1)
    lower = np.maximum((count - 1) // 2, 0)
    upper = count // 2
    low = np.take_along_axis(ordered, lower[..., None], axis=-1)[..., 0]
    high = np.take_along_axis(ordered, upper[..., None], axis=-1)[..., 0]
    return np.where(count > 0, (low + high) * 0.5, 0)


def weighted_median(values, weight):
    order = np.argsort(values, axis=-1)
    weight_sorted = np.take_along_axis(weight, order, axis=-1)
    cumulative = np.cumsum(weight_sorted, axis=-1)
    midpoint = cumulative[..., -1:] * 0.5
    index = np.argmax(cumulative >= midpoint, axis=-1)
    sample_index = np.take_along_axis(order, index[..., None], axis=-1)
    return np.nan_to_num(np.take_along_axis(values, sample_index, axis=-1)[..., 0])


def structure_weights(indices, center, features, valid, distance):
    magnitude, direction, texture = features
    amplitude_delta = (magnitude[indices] - magnitude[center][..., None]) / 8
    angle_delta = np.abs(direction[indices] - direction[center][..., None])
    angle_delta = np.minimum(angle_delta, np.pi - angle_delta)
    angle_delta = np.where(magnitude[center][..., None] >= 3, angle_delta, 0)
    texture_delta = (texture[indices] - texture[center][..., None]) / 10
    spatial_texture = valid * np.exp(-0.5 * (distance + texture_delta**2))
    amplitude = np.exp(-0.5 * amplitude_delta**2)
    angle = np.exp(-0.5 * (angle_delta / 0.40)**2)
    return spatial_texture, amplitude, angle


def effective_count(weight):
    return weight.sum(axis=-1)**2 / np.maximum(np.sum(weight**2, axis=-1), 1e-12)


def structure_median_mad(values, indices, center, features, valid, distance, count):
    base, amplitude, angle = structure_weights(indices, center, features, valid, distance)
    weight = base * amplitude * angle
    support = effective_count(weight)
    fallback = np.zeros(count.shape, np.float32)
    for relaxed, level in ((base * amplitude, 1), (base, 2)):
        insufficient = support < 6
        fallback[insufficient] = level
        weight = np.where(insufficient[..., None], relaxed, weight)
        support = effective_count(weight)
    insufficient = support < 6
    fallback[insufficient] = 3
    location = weighted_median(values, weight)
    if np.any(insufficient):
        location[insufficient] = row_median(values[insufficient], count[insufficient])
    deviations = np.abs(values - location[..., None])
    scale = weighted_median(deviations, weight)
    if np.any(insufficient):
        scale[insufficient] = row_median(deviations[insufficient], count[insufficient])
    return location, MAD_SCALE * scale, np.where(insufficient, count, support), fallback


def annular_statistics(image, outer, inner, statistic, sample_limit, model=None, centers=None):
    """Crop the ring at image borders. A zero sample limit uses every ring position."""
    if statistic == 'std':
        location, scale, support = annular_std(image, outer, inner)
        fallback = np.zeros_like(image)
    else:
        height, width = image.shape
        dy, dx = ring_offsets(outer, inner, sample_limit)
        padded = np.pad(image, outer, constant_values=np.nan).ravel()
        stride = width + 2 * outer
        offsets = dy * stride + dx
        distance = ((dy**2 + dx**2) / max(outer, 1)**2).astype(np.float32)
        if statistic == 'structure':
            keys = ['Gradient_Magnitude', 'Gradient_Orientation', 'Texture_Scale']
            features = [np.pad(model[key], outer, mode='edge').ravel() for key in keys]
        location = np.full_like(image, np.nan)
        scale = np.full_like(image, np.nan)
        support = np.zeros_like(image)
        fallback = np.full_like(image, np.nan)
        if centers is None:
            positions = np.arange(image.size, dtype=np.intp)
        else:
            positions = centers[0] * width + centers[1]
        step = max(1, 650_000 // len(dx))
        for start in range(0, len(positions), step):
            y, x = np.divmod(positions[start:start + step], width)
            center = (y + outer) * stride + x + outer
            indices = center[..., None] + offsets
            values = padded[indices]
            valid = np.isfinite(values)
            count = valid.sum(axis=-1)
            if statistic == 'structure':
                mid, mad, local_support, level = structure_median_mad(
                    values, indices, center, features, valid, distance, count)
            else:
                mid = row_median(values, count)
                mad = MAD_SCALE * row_median(np.abs(values - mid[..., None]), count)
                local_support, level = count, 0
            location[y, x], scale[y, x] = mid, mad
            support[y, x], fallback[y, x] = local_support, level
    return {'Background_Location': location, 'Background_Raw_Scale': scale,
            'Background_Support': support, 'Background_Fallback': fallback}


def golden_highpass_texture(model, window):
    reference = model['Reference']
    mean, _ = local_mean_std(reference, window)
    result = annular_statistics(reference - mean, window // 2, -1, 'mad', 0)
    return result['Background_Raw_Scale']


def significant(contrast, local, floor):
    raw_scale = local['Background_Raw_Scale']
    support = local['Background_Support']
    effective = np.maximum(raw_scale, np.where(
        support < 6, np.float32(2 * floor), np.float32(floor)))
    score = (contrast - local['Background_Location']) / effective
    score[support < 1] = 0
    return effective, score.astype(np.float32)
