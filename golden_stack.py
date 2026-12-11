"""Prototype for stacking aligned 8-bit wafer Die frames into four TIFF maps."""

import argparse
import csv
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw


WINDOW = 64
STEP = 32
HALO = 64
TILE = 512
MIN_DIES = 12
MAD_SCALE = np.float32(1.4826)
TUKEY_FACTOR = np.float32(2.0)
TUKEY_ITERATIONS = 5


def estimate_shift(reference, moving):
    """Return the translation from reference coordinates to moving coordinates."""
    height, width = reference.shape
    roi_height, roi_width = min(height, 2048), min(width, 1600)
    y = (height - roi_height) // 2
    roi = np.s_[y:y + roi_height, :roi_width]
    ref = reference[roi].astype(np.float32)
    src = moving[roi].astype(np.float32)
    ref -= ref.mean()
    src -= src.mean()
    hann = cv2.createHanningWindow((roi_width, roi_height), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ref, src, hann)
    return dx, dy, response


def align_image(image, dx, dy):
    """Resample once with cubic interpolation and mark uncovered footprints."""
    height, width = image.shape
    source = image.astype(np.float32)
    if dx == 0 and dy == 0:
        return source
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = cv2.warpAffine(source, matrix, (width, height),
                             flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    np.clip(aligned, 0, 255, out=aligned)
    # OpenCV quantizes cubic weights to 1/32-pixel phases. Integer phases
    # use the center alone, so exact translations keep their valid edge pixels.
    for size, shift, axis in ((width, dx, 1), (height, dy, 0)):
        phase = round(shift * 32) / 32
        coords = np.arange(size) + phase
        if float(phase).is_integer():
            valid = (coords >= 0) & (coords < size)
        else:
            valid = (coords >= 1) & (coords < size - 2)
        if axis == 0:
            aligned[~valid, :] = np.nan
        else:
            aligned[:, ~valid] = np.nan
    return aligned


def quantile_sorted(values, count, probability):
    position = (count.astype(np.float32) - 1) * probability
    lower = position.astype(np.intp)
    upper = np.ceil(position).astype(np.intp)
    a = np.take_along_axis(values, lower[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(values, upper[..., None], axis=-1)[..., 0]
    return a + (b - a) * (position - lower).astype(np.float32)


def highpass(image):
    return image - cv2.GaussianBlur(image, (13, 13), 2)


def smooth_step(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def windows(height, width):
    def starts(size):
        last = max(size - WINDOW, 0)
        return sorted(set(range(0, last + 1, STEP)) | {last})

    for y in starts(height):
        for x in starts(width):
            yield np.s_[y:y + WINDOW, x:x + WINDOW]


def measure_texture(residual, regions):
    n, height, width = residual.shape
    weight = np.hanning(WINDOW + 2)[1:-1].astype(np.float32)
    feather = np.outer(weight, weight)
    scores = np.zeros((height, width), np.float32)
    weights = np.zeros_like(scores)
    energies = []
    for roi in regions:
        patch = residual[(slice(None),) + roi][:, ::2, ::2]
        # Include a zero-centered bin so quantization noise has low entropy.
        code = np.clip(np.rint(patch * 0.5), -8, 8).astype(np.int32) + 8
        counts = np.bincount((code + np.arange(n)[:, None, None] * 17).ravel(),
                             minlength=17 * n).reshape(n, 17)
        prob = counts / (patch.shape[1] * patch.shape[2])
        log_prob = np.log(np.maximum(prob, 1e-12))
        entropy = np.median(-np.sum(prob * log_prob, axis=1)) / np.log(17)
        energy = np.sqrt(np.mean(np.minimum(patch * patch, 144), axis=(1, 2)))
        score = min(smooth_step(entropy, 0.23, 0.52),
                    smooth_step(np.median(energy), 1.3, 4.5))
        patch_weight = feather[:roi[0].stop - roi[0].start, :roi[1].stop - roi[1].start]
        patch_weight = patch_weight[:scores[roi].shape[0], :scores[roi].shape[1]]
        scores[roi] += score * patch_weight
        weights[roi] += patch_weight
        energies.append(energy)
    return scores / weights, weights, feather, energies


def mark_cracks(z_score, rejected):
    """Reject rare elongated, same-sign residuals at either polarity."""
    support_limit = max(1, int(0.20 * z_score.shape[0]))
    for polarity in (1, -1):
        signed = z_score * polarity
        grow = signed >= 2.1
        rare = grow.sum(axis=0) <= support_limit
        for index, candidates in enumerate(grow):
            candidates = candidates & rare
            seeds = (signed[index] >= 3.2) & candidates
            if not np.any(seeds):
                continue
            _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
            for label in np.unique(labels[seeds]):
                x, y, w, h, area = stats[label]
                if max(w, h) < 5 or area < 5:
                    continue
                component = labels[y:y + h, x:x + w] == label
                points = np.column_stack(np.nonzero(component)).astype(np.float32)
                points -= points.mean(axis=0)
                minor, major = np.linalg.eigvalsh(points.T @ points / area)
                if major >= 6.25 * max(minor, 0.1):
                    rejected[index, y:y + h, x:x + w] |= component


def add_texture(images, accepted, count, center, texture, regions, weights, feather, energies):
    acc = np.zeros_like(center)
    material_edge = cv2.GaussianBlur(center, (7, 7), 1.2)
    gx = cv2.Sobel(material_edge, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(material_edge, cv2.CV_32F, 0, 1, scale=0.125)
    edge = cv2.dilate(cv2.magnitude(gx, gy), np.ones((5, 5), np.uint8))
    strength = 0.5 * texture * (1 - smooth_step(edge, 4, 9)) * (count >= MIN_DIES)
    for roi, energy in zip(regions, energies):
        if not np.any(strength[roi] > 0):
            continue
        index_roi = (slice(None),) + roi
        allowed = accepted[index_roi]
        fraction = allowed.mean(axis=(1, 2))
        possible = np.flatnonzero(fraction >= 0.98)
        if not len(possible):
            continue
        distance = np.abs(energy[possible] - np.median(energy))
        donor = possible[np.argmin(distance)]
        patch = images[(donor,) + roi]
        valid = allowed[donor]
        difference = np.where(valid, patch - center[roi], 0)
        band = np.where(valid, highpass(difference), 0)
        h, w = band.shape
        acc[roi] += band * feather[:h, :w]
    return center + strength * (acc / weights)


def build_tile(images, adaptive=True, donate=True):
    """Build full-resolution float maps. The Die axis is first on input."""
    valid = np.isfinite(images)
    valid_count = valid.sum(axis=0)
    if np.any(valid_count == 0):
        raise ValueError('Every output pixel needs at least one geometrically valid Die')
    ordered = np.ascontiguousarray(np.moveaxis(images, 0, -1))
    ordered.sort(axis=-1)
    initial = quantile_sorted(ordered, valid_count, 0.5)
    del ordered

    # Remove spatially slow residual only for the rejection decision. The
    # unnormalized aligned samples go directly into all four output maps.
    residual = np.stack([highpass(np.where(mask, image - initial, 0))
                         for image, mask in zip(images, valid)])
    n, height, width = images.shape
    regions = list(windows(height, width))
    if adaptive:
        texture, weights, feather, energies = measure_texture(residual, regions)
    else:
        texture = np.zeros((height, width), np.float32)

    hp = np.ascontiguousarray(np.moveaxis(np.where(valid, residual, np.nan), 0, -1))
    hp.sort(axis=-1)
    hp_center = quantile_sorted(hp, valid_count, 0.5)
    np.subtract(hp, hp_center[..., None], out=hp)
    np.abs(hp, out=hp)
    hp.sort(axis=-1)
    noise = np.maximum(MAD_SCALE * quantile_sorted(hp, valid_count, 0.5), 1.15)
    del hp
    residual -= hp_center
    residual /= noise
    residual[~valid] = 0
    rejected = np.abs(residual) > (3 + texture)
    mark_cracks(residual, rejected)
    del residual

    accepted = valid & ~rejected
    empty = ~np.any(accepted, axis=0)
    accepted[:, empty] = valid[:, empty]
    count = accepted.sum(axis=0)
    clean = np.ascontiguousarray(np.moveaxis(np.where(accepted, images, np.nan), 0, -1))
    clean.sort(axis=-1)
    center = quantile_sorted(clean, count, 0.5)
    low = quantile_sorted(clean, count, 0.05)
    high = quantile_sorted(clean, count, 0.95)
    np.subtract(clean, center[..., None], out=clean)
    np.abs(clean, out=clean)
    clean.sort(axis=-1)
    sigma = MAD_SCALE * quantile_sorted(clean, count, 0.5)
    del clean

    golden = center
    if adaptive and donate and n >= MIN_DIES:
        golden = add_texture(images, accepted, count, center, texture, regions, weights,
                             feather, energies)
    return {'golden': np.clip(golden, low, high), 'min': low, 'max': high,
            'sigma': sigma, 'center': center, 'count': count.astype(np.uint8),
            'rejected': (valid_count - count).astype(np.uint8), 'texture': texture}


def build_tukey_tile(images):
    """Fit high-pass residuals with Tukey weights and stack raw gray levels."""
    valid = np.isfinite(images)
    valid_count = valid.sum(axis=0)
    if np.any(valid_count == 0):
        raise ValueError('Every output pixel needs at least one geometrically valid Die')
    ordered = np.ascontiguousarray(np.moveaxis(images, 0, -1))
    ordered.sort(axis=-1)
    initial = quantile_sorted(ordered, valid_count, 0.5)

    residual = np.stack([highpass(np.where(mask, image - initial, 0))
                         for image, mask in zip(images, valid)])
    ordered[...] = np.moveaxis(np.where(valid, residual, np.nan), 0, -1)
    ordered.sort(axis=-1)
    location = quantile_sorted(ordered, valid_count, 0.5)
    ordered -= location[..., None]
    np.abs(ordered, out=ordered)
    ordered.sort(axis=-1)
    scale = np.maximum(MAD_SCALE * quantile_sorted(ordered, valid_count, 0.5), 1.15)
    cutoff = TUKEY_FACTOR * scale

    weights = np.empty_like(residual)
    for _ in range(TUKEY_ITERATIONS):
        np.subtract(residual, location, out=weights)
        weights /= cutoff
        np.square(weights, out=weights)
        np.subtract(1, weights, out=weights)
        np.maximum(weights, 0, out=weights)
        np.square(weights, out=weights)
        weights[~valid] = 0

        weight_sum = weights.sum(axis=0)
        empty = weight_sum == 0
        if np.any(empty):
            y, x = np.nonzero(empty)
            distances = np.abs(residual[:, y, x] - location[y, x])
            closest = np.argmin(np.where(valid[:, y, x], distances, np.inf), axis=0)
            weights[closest, y, x] = 1
            weight_sum[empty] = 1
        location = (weights * residual).sum(axis=0) / weight_sum

    accepted = weights > 0
    count = accepted.sum(axis=0)
    golden = np.sum(weights * images, axis=0, where=accepted) / weight_sum
    ordered[...] = np.moveaxis(np.where(accepted, images, np.nan), 0, -1)
    ordered.sort(axis=-1)
    low = ordered[..., 0].copy()
    high = np.take_along_axis(ordered, (count - 1)[..., None], axis=-1)[..., 0]
    center = quantile_sorted(ordered, count, 0.5)
    ordered -= center[..., None]
    np.abs(ordered, out=ordered)
    ordered.sort(axis=-1)
    sigma = MAD_SCALE * quantile_sorted(ordered, count, 0.5)
    return {'golden': np.clip(golden, low, high), 'min': low, 'max': high,
            'sigma': sigma, 'center': center, 'count': count.astype(np.uint8),
            'rejected': (valid_count - count).astype(np.uint8)}


def read_die(path):
    with Image.open(path) as img:
        if img.mode != 'L' or img.n_frames != 1:
            raise ValueError(f'Expected a single 8-bit grayscale frame: {path}')
        return np.asarray(img)


def find_die_paths(input_dir):
    return sorted(path for path in input_dir.glob('*/*.tif')
                  if re.fullmatch(r'-?\d+_-?\d+', path.parent.name))


def write_tiff(path, array):
    Image.fromarray(array).save(path, format='TIFF', compression='raw')
    with Image.open(path) as img:
        readback = np.asarray(img)
        if img.tag_v2.get(259) != 1 or readback.dtype != array.dtype:
            raise RuntimeError(f'Unexpected TIFF encoding or dtype: {path}')
        if not np.array_equal(readback, array):
            raise RuntimeError(f'TIFF readback differs: {path}')


def process_all(aligned, stack_tile):
    _, height, width = aligned.shape
    names = ('golden', 'min', 'max', 'sigma', 'count', 'rejected', 'donation')
    types = (np.uint8, np.uint8, np.uint8, np.float32, np.uint8, np.uint8, np.float32)
    maps = {name: np.empty((height, width), dtype=dtype) for name, dtype in zip(names, types)}
    for y in range(0, height, TILE):
        y1 = min(height, y + TILE)
        y0h = max(0, y - HALO)
        for x in range(0, width, TILE):
            x1 = min(width, x + TILE)
            x0h = max(0, x - HALO)
            block = np.asarray(aligned[:, y0h:min(height, y1 + HALO),
                                       x0h:min(width, x1 + HALO)])
            result = stack_tile(block)
            core = np.s_[y - y0h:y1 - y0h, x - x0h:x1 - x0h]
            result_roi = np.s_[y:y1, x:x1]
            maps['golden'][result_roi] = np.rint(result['golden'][core])
            maps['min'][result_roi] = np.floor(result['min'][core])
            maps['max'][result_roi] = np.ceil(result['max'][core])
            for name in ('sigma', 'count', 'rejected'):
                maps[name][result_roi] = result[name][core]
            maps['donation'][result_roi] = result['golden'][core] - result['center'][core]
        print(f'Stacked {y1}/{height} rows', flush=True)
    if np.any(maps['min'] > maps['golden']) or np.any(maps['golden'] > maps['max']):
        raise RuntimeError('Min/Golden/Max ordering failed')
    return maps


def compare_regions(aligned, paths, anchor_index, maps, stack_tile, method):
    _, height, width = aligned.shape
    if (height, width) != (4096, 4096) or len(paths) < 20:
        return {}

    # Keep the texture crop from the first run fixed for paired comparisons.
    regions = [('flat', 2274, 474), ('dense_pattern', 446, 1246),
               ('pattern_edge', 1161, 1356), ('texture_peak', 1120, 3936)]
    held_out = [i for i in range(3, len(paths), 6) if i != anchor_index]
    training = [i for i in range(len(paths)) if i not in held_out]
    report = {'holdout': [paths[i].parent.name for i in held_out], 'regions': {}}
    delta_key = 'donation_rms_dn' if method == 'adaptive' else 'golden_minus_center_rms_dn'
    preview = Image.new('RGB', (6 * 144, len(regions) * 154), '#202020')
    draw = ImageDraw.Draw(preview)
    for row, (name, x, y) in enumerate(regions):
        border = np.s_[:, y - 96:y + 96, x - 96:x + 96]
        crop = np.asarray(aligned[border])
        train = crop[training]
        fixed = build_tile(train, adaptive=False)
        active = stack_tile(train)
        mid = np.s_[72:120, 72:120]
        left_check = crop[held_out, mid[0], mid[1]]
        fixed_range = (fixed['min'][mid], fixed['max'][mid])
        active_range = (active['min'][mid], active['max'][mid])
        info = {'center_xy': [int(x), int(y)], 'sample_width': 48}
        for key, result, interval in (('fixed_mad', fixed, fixed_range), (method, active, active_range)):
            lower, upper = interval
            selected = result['golden'][mid]
            benchmark = highpass(result['center'][mid])
            info[key] = {
                'holdout_coverage_percent': float(100 * np.mean((left_check >= lower) & (left_check <= upper))),
                'interval_median_dn': float(np.median(upper - lower)),
                'golden_hp_rms_dn': float(np.sqrt(np.mean(highpass(selected) ** 2))),
                'center_hp_rms_dn': float(np.sqrt(np.mean(benchmark ** 2))),
                delta_key: float(np.sqrt(np.mean((selected - result['center'][mid]) ** 2))),
            }

        # Repeat the same injection on four training Die so its influence can
        # exceed a 5% quantile. Compare with the paired unmodified stack.
        rng = np.random.default_rng(120 + row)
        trials = []
        for amplitude in (-24, 24):
            injected = train.copy()
            for idx in rng.choice(len(training), 4, replace=False):
                injected[idx, 81:112, 96] = np.clip(injected[idx, 81:112, 96] + amplitude, 0, 255)
            before_after = stack_tile(injected)
            line = np.s_[81:112, 96]
            difference = {k: float(np.percentile(np.abs(before_after[k][line] - active[k][line]), 95))
                          for k in ('golden', 'min', 'max', 'sigma')}
            trials.append({'amplitude_dn': amplitude, 'dies': 4, 'p95_change_dn': difference})
        info['injected_line'] = trials
        report['regions'][name] = info

        view = np.s_[y - 64:y + 64, x - 64:x + 64]
        sigma = np.rint(np.clip(maps['sigma'][view] * (255 / 25), 0, 255)).astype(np.uint8)
        delta = np.rint(np.clip(128 + 16 * maps['donation'][view], 0, 255)).astype(np.uint8)
        panels = [np.rint(crop[anchor_index, 32:160, 32:160]).astype(np.uint8),
                  maps['golden'][view], maps['min'][view], maps['max'][view], sigma, delta]
        labels = ['Source 6_6', 'Golden', 'Min', 'Max', 'Sigma 0-25 DN', 'Golden - center']
        for col, (label, panel) in enumerate(zip(labels, panels)):
            px, py = col * 144 + 8, row * 154
            draw.text((px, py + 2), (name if col == 0 else label), fill='white')
            preview.paste(Image.fromarray(panel), (px, py + 18))
    return report, preview


def run(input_dir, output_dir, method='adaptive'):
    cv2.setNumThreads(2)
    stack_tile = {'adaptive': build_tile, 'tukey': build_tukey_tile}[method]
    paths = find_die_paths(input_dir)
    anchor_index = next((i for i, p in enumerate(paths) if p.parent.name == '6_6'), None)
    if anchor_index is None or len(paths) < MIN_DIES:
        raise ValueError(f'Need at least {MIN_DIES} input TIFFs including a frame under 6_6')
    anchor = read_die(paths[anchor_index])
    output_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    alignment_rows = []
    with tempfile.TemporaryDirectory(prefix='golden-aligned-', dir=output_dir) as tmp:
        aligned = np.lib.format.open_memmap(Path(tmp) / 'aligned.npy', mode='w+',
                                            dtype=np.float32, shape=(len(paths), *anchor.shape))
        try:
            for index, path in enumerate(paths):
                image = read_die(path)
                if image.shape != anchor.shape:
                    raise ValueError(f'Unexpected dimensions: {path}')
                dx, dy, response = (0., 0., 1.) if index == anchor_index else estimate_shift(anchor, image)
                if not np.all(np.isfinite([dx, dy, response])) or response < 0.15 or max(abs(dx), abs(dy)) > 16:
                    raise RuntimeError(f'Unreliable phase correlation on {path}: {(dx, dy, response)}')
                frame = align_image(image, dx, dy)
                aligned[index] = frame
                alignment_rows.append((path.parent.name, dx, dy, response, float(np.median(image))))
                if (index + 1) % 8 == 0 or index + 1 == len(paths):
                    print(f'Aligned {index + 1}/{len(paths)} Die', flush=True)
            aligned.flush()
            maps = process_all(aligned, stack_tile)
            diagnostic = compare_regions(aligned, paths, anchor_index, maps, stack_tile, method)
        finally:
            del aligned

    with (output_dir / 'alignment.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(('die', 'dx_px', 'dy_px', 'phase_response', 'source_median_dn'))
        writer.writerows(alignment_rows)
    for name in ('golden', 'min', 'max', 'sigma', 'count'):
        write_tiff(output_dir / f'{name}.tif', maps[name])
    report = {'method': method, 'shape_hw': list(anchor.shape), 'count': len(paths),
              'low_support_pixels': int(np.count_nonzero(maps['count'] < MIN_DIES)),
              'mean_rejected_samples_per_pixel': float(maps['rejected'].mean()),
              'golden_changed_pixels': int(np.count_nonzero(np.abs(maps['donation']) >= 0.5))}
    if method == 'tukey':
        report.update(clipper_factor=float(TUKEY_FACTOR), iterations=TUKEY_ITERATIONS,
                      scale='Fixed 1.4826 * initial high-pass MAD; floor 1.15 DN',
                      envelope='Actual raw grayscale extrema of the fifth round positive-weight samples')
    if diagnostic:
        regional, preview = diagnostic
        report.update(regional)
        preview.save(output_dir / 'preview.png')
    report['elapsed_seconds'] = round(perf_counter() - start, 2)
    (output_dir / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'regions'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, required=True, help='New directory for the result images')
    parser.add_argument('--method', choices=('adaptive', 'tukey'), default='adaptive')
    args = parser.parse_args()
    run(args.input, args.output, args.method)
