"""Tukey stacking of registered, 8-bit Die TIFFs using reflected neighborhoods."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw

from golden_stack import MAD_SCALE, TUKEY_FACTOR, TUKEY_ITERATIONS
from golden_stack import highpass, quantile_sorted, read_die, write_tiff


WINDOW = 5
HALO = 6 + WINDOW // 2  # Gaussian radius plus the neighborhood radius.
TILE_H = 32
TILE_W = 256
NAMES = ('golden', 'min', 'max', 'sigma', 'count')


def pool_neighborhood(images, core, window):
    radius = window // 2
    layers_last = np.ascontiguousarray(np.moveaxis(images, 0, -1))
    if radius:
        layers_last = np.pad(layers_last, ((radius, radius), (radius, radius), (0, 0)),
                             mode='reflect')
    patches = sliding_window_view(layers_last, (window, window), axis=(0, 1))[core]
    patches = np.ascontiguousarray(patches.transpose(0, 1, 3, 4, 2))
    return patches.reshape(*patches.shape[:2], -1)


def build_neighborhood_tile(images, core=np.s_[:, :], window=WINDOW):
    initial = np.median(images, axis=0).astype(np.float32)
    detail = np.stack([highpass(frame - initial) for frame in images])
    residual = pool_neighborhood(detail, core, window)
    del detail

    location = np.median(residual, axis=-1)
    weights = np.subtract(residual, location[..., None])
    np.abs(weights, out=weights)
    mad = np.median(weights, axis=-1, overwrite_input=True)
    cutoff = TUKEY_FACTOR * np.maximum(MAD_SCALE * mad, 1.15)

    for _ in range(TUKEY_ITERATIONS):
        np.subtract(residual, location[..., None], out=weights)
        weights /= cutoff[..., None]
        np.square(weights, out=weights)
        np.subtract(1, weights, out=weights)
        np.maximum(weights, 0, out=weights)
        np.square(weights, out=weights)
        weight_sum = weights.sum(axis=-1)
        location = np.einsum('...n,...n->...', weights, residual) / weight_sum
    del residual

    raw = pool_neighborhood(images, core, window)
    accepted = weights > 0
    count = accepted.sum(axis=-1, dtype=np.uint16)
    golden = np.einsum('...n,...n->...', weights, raw, dtype=np.float32) / weight_sum
    del weights

    # Integers keep the extrema exact and permit a fast stable radix sort.
    ordered = raw.astype(np.int16)
    ordered[~accepted] = 256
    ordered.sort(axis=-1, kind='stable')
    low = ordered[..., 0].astype(np.uint8)
    high = np.take_along_axis(ordered, (count - 1)[..., None], axis=-1)[..., 0].astype(np.uint8)
    median = quantile_sorted(ordered, count, 0.5)
    invalid = ordered == 256
    ordered *= 2
    ordered -= (median * 2).astype(np.int16)[..., None]
    np.abs(ordered, out=ordered)
    ordered[invalid] = 512
    ordered.sort(axis=-1, kind='stable')
    sigma = (MAD_SCALE * 0.5 * quantile_sorted(ordered, count, 0.5)).astype(np.float32)
    return {'golden': np.clip(golden, low, high), 'min': low, 'max': high,
            'sigma': sigma, 'count': count}


def calculate_maps(images, workers):
    _, height, width = images.shape
    dtypes = (np.uint8, np.uint8, np.uint8, np.float32, np.uint16)
    maps = {name: np.empty((height, width), dtype=dtype) for name, dtype in zip(NAMES, dtypes)}

    def calculate_tile(tile):
        y, x = tile
        y1, x1 = min(height, y + TILE_H), min(width, x + TILE_W)
        y0h, x0h = max(0, y - HALO), max(0, x - HALO)
        block = images[:, y0h:y1 + HALO, x0h:x1 + HALO]
        core = np.s_[y - y0h:y1 - y0h, x - x0h:x1 - x0h]
        values = build_neighborhood_tile(block, core)
        values['golden'] = np.rint(values['golden']).astype(np.uint8)
        return np.s_[y:y1, x:x1], values

    coords = [(y, x) for y in range(0, height, TILE_H) for x in range(0, width, TILE_W)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for roi, result in executor.map(calculate_tile, coords):
            for name in NAMES:
                maps[name][roi] = result[name]
            if roi[1].stop == width and (roi[0].stop % 512 == 0 or roi[0].stop == height):
                print(f'Stacked {roi[0].stop}/{height} rows', flush=True)
    return maps


def compare_regions(images, paths, maps):
    if images.shape[1:] != (4096, 4096):
        return {}, None

    regions = [('flat', 2274, 474), ('dense_pattern', 446, 1246),
               ('pattern_edge', 1161, 1356), ('texture', 1120, 3936)]
    anchor_index = next(i for i, p in enumerate(paths) if p.name.startswith('0_6_'))
    held_out = np.array([i for i in range(3, len(paths), 6) if i != anchor_index])
    train_ids = np.setdiff1d(np.arange(len(paths)), held_out)
    preview = Image.new('RGB', (6 * 144, len(regions) * 154), '#202020')
    draw = ImageDraw.Draw(preview)
    report = {'holdout': [paths[i].name for i in held_out], 'regions': {}}
    for row, (name, x, y) in enumerate(regions):
        block = images[:, y - 72:y + 72, x - 72:x + 72]
        crop = np.s_[8:136, 8:136]
        baseline = build_neighborhood_tile(block, crop, window=1)
        local = np.s_[48:96, 48:96]
        holdout_values = block[(held_out,) + local]
        info = {'center_xy': [x, y]}
        for window in (1, WINDOW):
            result = build_neighborhood_tile(block[train_ids], local, window=window)
            lower, upper = result['min'], result['max']
            detail = highpass(result['golden'])
            info[f'{window}x{window}'] = {
                'holdout_coverage_percent': float(100 * np.mean((holdout_values >= lower) &
                                                                 (holdout_values <= upper))),
                'interval_median_dn': float(np.median(upper - lower)),
                'golden_hp_rms_dn': float(np.sqrt(np.mean(detail ** 2))),
            }
        report['regions'][name] = info

        view = np.s_[y - 64:y + 64, x - 64:x + 64]
        sigma = np.rint(np.clip(maps['sigma'][view] * (255 / 25), 0, 255)).astype(np.uint8)
        panels = [block[(anchor_index,) + crop], np.rint(baseline['golden']).astype(np.uint8),
                  maps['golden'][view], maps['min'][view], maps['max'][view], sigma]
        labels = [name, 'Golden 1x1', 'Golden 5x5', 'Min 5x5', 'Max 5x5', 'Sigma 0-25 DN']
        for col, (label, panel) in enumerate(zip(labels, panels)):
            px, py = col * 144 + 8, row * 154
            draw.text((px, py + 2), label, fill='white')
            preview.paste(Image.fromarray(panel), (px, py + 18))
    return report, preview


def run(input_dir, output_dir, workers):
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    if not paths or len(paths) * WINDOW**2 > np.iinfo(np.uint16).max:
        raise ValueError('The input should contain 1 to 2621 aligned 8-bit TIFFs')
    cv2.setNumThreads(1)
    output_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    first = read_die(paths[0])
    images = np.empty((len(paths), *first.shape), np.uint8)
    images[0] = first
    for index, path in enumerate(paths[1:], start=1):
        image = read_die(path)
        if image.shape != first.shape:
            raise ValueError(f'Expected TIFF size {first.shape}: {path}')
        images[index] = image
    print(f'Loaded {len(paths)} prealigned Die from {input_dir}', flush=True)

    maps = calculate_maps(images, workers)
    if np.any(maps['min'] > maps['golden']) or np.any(maps['golden'] > maps['max']):
        raise RuntimeError('Min/Golden/Max ordering failed')
    for name in NAMES:
        write_tiff(output_dir / f'{name}.tif', maps[name])
    comparison, preview = compare_regions(images, paths, maps)
    if preview is not None:
        preview.save(output_dir / 'preview.png')
    report = {'input': str(input_dir.resolve()), 'registration': 'input images already aligned',
              'shape_hw': list(first.shape), 'dies': len(paths), 'neighborhood': [WINDOW, WINDOW],
              'padding': 'reflect, excluding the edge sample', 'clipper_factor': float(TUKEY_FACTOR),
              'iterations': TUKEY_ITERATIONS, 'candidates_per_pixel': len(paths) * WINDOW**2,
              'count_range': [int(maps['count'].min()), int(maps['count'].max())],
              'mean_positive_weight_samples': float(maps['count'].mean()),
              'elapsed_seconds': round(perf_counter() - start, 2), **comparison}
    (output_dir / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'regions'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'img_all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.input, args.output, args.workers)
