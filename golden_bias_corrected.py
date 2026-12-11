"""Build Golden and percentile-trimmed maps from aligned Die after bias correction."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from golden_stack import quantile_sorted, read_die, write_tiff


WINDOWS = (255, 127, 63)
REGIONS = {'flat': (2274, 474), 'dense_pattern': (446, 1246), 'pattern_edge': (1161, 1356)}


def correct_die(image, reference):
    residual = image - reference
    for width in WINDOWS:
        residual -= cv2.blur(residual, (width, width), borderType=cv2.BORDER_REFLECT_101)
    return residual + reference


def summarize_chunk(stack):
    ordered = np.ascontiguousarray(np.moveaxis(stack, 0, -1))
    ordered.sort(axis=-1)
    count = np.full(ordered.shape[:-1], len(stack))
    lower = quantile_sorted(ordered, count, 0.1)
    upper = quantile_sorted(ordered, count, 0.90)
    keep = (ordered >= lower[..., None]) & (ordered <= upper[..., None])
    return {
        'golden': np.floor(quantile_sorted(ordered, count, 0.5) + 0.5).astype(np.uint8),
        'min': np.min(ordered, axis=-1, where=keep, initial=255),
        'max': np.max(ordered, axis=-1, where=keep, initial=0),
        'sigma': np.std(ordered, axis=-1, where=keep, dtype=np.float64).astype(np.float32),
    }


def verify_points(images, maps):
    height, width = images.shape[1:]
    points = [(0, 0), (width // 2, height // 2), (width - 1, height - 1)]
    points += [(x, y) for x, y in REGIONS.values() if x < width and y < height]
    for x, y in points:
        values = images[:, y, x]
        lower, upper = np.percentile(values, (10, 90), method='linear')
        kept = values[(values >= lower) & (values <= upper)]
        assert maps['golden'][y, x] == int(np.median(values) + 0.5)
        assert maps['min'][y, x] == min(kept) and maps['max'][y, x] == max(kept)
        np.testing.assert_allclose(maps['sigma'][y, x], np.std(kept, ddof=0), rtol=1e-7)
        print(f'Checked ({x}, {y}) P10={lower:.2f} P90={upper:.2f} n={len(kept)}', flush=True)


def run(input_dir, output_dir):
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    if len(paths) != 46:
        raise ValueError(f'Expected 46 aligned Die, found {len(paths)}')
    if output_dir.exists():
        raise FileExistsError(output_dir)
    cv2.setNumThreads(3)
    images = np.stack([read_die(p) for p in paths])
    height, width = images.shape[1:]
    rows = [slice(y, y + 128) for y in range(0, height, 128)]
    ref = np.empty((height, width), np.float32)
    for part in rows:
        ref[part] = np.median(images[:, part], axis=0)

    rois = {name: np.s_[y - 24:y + 24, x - 24:x + 24]
            for name, (x, y) in REGIONS.items() if 24 <= x <= width - 24 and 24 <= y <= height - 24}
    before = {name: np.abs(images[(slice(None),) + roi] - ref[roi])
              for name, roi in rois.items()}
    clipped_rates = []
    out_of_range = 0
    for index, image in enumerate(images):
        corrected = correct_die(image, ref)
        out_of_range += np.count_nonzero((corrected < 0) | (corrected > 255))
        rounded = np.floor(corrected + 0.5)
        clipped_rates.append(np.mean((rounded < 0) | (rounded > 255)))
        image[:] = np.clip(rounded, 0, 255)
        if (index + 1) % 8 == 0 or index + 1 == len(images):
            print(f'Corrected {index + 1}/{len(images)} Die', flush=True)

    for name, roi in rois.items():
        after = np.abs(images[(slice(None),) + roi] - ref[roi])
        pre, post = [np.percentile(a, (50, 95)) for a in (before[name], after)]
        print(f'{name}: median |residual| {pre[0]:.2f} -> {post[0]:.2f} DN; '
              f'P95 {pre[1]:.2f} -> {post[1]:.2f} DN', flush=True)
    print(f'Byte clipping {100 * np.mean(clipped_rates):.4f}%; per Die '
          f'{100 * min(clipped_rates):.4f}% to {100 * max(clipped_rates):.4f}%; '
          f'float outside [0, 255] {100 * out_of_range / images.size:.4f}%', flush=True)

    maps = {name: np.empty(ref.shape, dtype) for name, dtype in
            [('golden', np.uint8), ('min', np.uint8), ('max', np.uint8), ('sigma', np.float32)]}
    for part in rows:
        for name, data in summarize_chunk(images[:, part]).items():
            maps[name][part] = data
    verify_points(images, maps)
    assert np.all(maps['min'] <= maps['golden']) and np.all(maps['golden'] <= maps['max'])
    assert np.isfinite(maps['sigma']).all() and np.all(maps['sigma'] >= 0)
    output_dir.mkdir()
    for name, data in maps.items():
        write_tiff(output_dir / f'{name}.tif', data)
    print(f'Four uncompressed TIFFs verified at {output_dir.resolve()}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'img_all')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)
