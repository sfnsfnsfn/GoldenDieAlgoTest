"""Compare equivalent NumPy and Numba annular MAD implementations."""

import argparse
from pathlib import Path
from time import perf_counter

import numba
import numpy as np

from .local import annular_statistics, ring_offsets
from .results import read_tiff, save_csv, save_json


@numba.njit
def kth_value(values, count, k):
    """Select one order statistic by partitioning the populated part of a scratch row."""
    left, right = 0, count - 1
    while left < right:
        pivot = values[(left + right) // 2]
        i, j = left, right
        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                i += 1
                j -= 1
        if k <= j:
            right = j
        elif k >= i:
            left = i
        else:
            break
    return values[k]


@numba.njit
def median_in_place(values, count):
    high = kth_value(values, count, count // 2)
    if count % 2:
        return high
    low = kth_value(values, count, count // 2 - 1)
    return (low + high) * np.float32(0.5)


@numba.njit(parallel=True)
def annular_mad_numba(image, dy, dx):
    """Use the same offset stencil, cropped boundary, median, and MAD as NumPy."""
    height, width = image.shape
    location = np.zeros_like(image)
    scale = np.zeros_like(image)
    support = np.zeros_like(image)
    for y in numba.prange(height):
        values = np.empty(len(dx), np.float32)
        for x in range(width):
            count = 0
            for index in range(len(dx)):
                yy, xx = y + dy[index], x + dx[index]
                if 0 <= yy < height and 0 <= xx < width:
                    sample = image[yy, xx]
                    if np.isfinite(sample):
                        values[count] = sample
                        count += 1
            if count:
                center = median_in_place(values, count)
                location[y, x], support[y, x] = center, count
                for index in range(count):
                    values[index] = abs(values[index] - center)
                scale[y, x] = np.float32(1.4826) * median_in_place(values, count)
    return location, scale, support


def compare(image, outer, inner, limit, source, domain):
    start = perf_counter()
    numpy_maps = annular_statistics(image, outer, inner, 'mad', limit)
    numpy_s = perf_counter() - start
    dy, dx = ring_offsets(outer, inner, limit)
    start = perf_counter()
    numba_maps = annular_mad_numba(image, dy.copy(), dx.copy())
    numba_s = perf_counter() - start
    names = ('Background_Location', 'Background_Raw_Scale', 'Background_Support')
    errors = [float(np.max(np.abs(numpy_maps[name] - actual)))
              for name, actual in zip(names, numba_maps)]
    if max(errors) > 1e-5:
        raise ValueError(f'{source}: NumPy and Numba differ: {errors}')
    return {'image': source, 'domain': domain, 'pixels': int(image.size),
            'ring_positions': len(dx), 'numpy_s': numpy_s, 'numba_s': numba_s,
            'location_max_abs_error': errors[0], 'scale_max_abs_error': errors[1],
            'support_max_abs_error': errors[2]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--threads', default=2, type=int)
    parser.add_argument('--images', nargs='+', help='Optional stems to benchmark')
    parser.add_argument('--full-ring-only', action='store_true',
                        help='Compare the complete 216-position ring on real image crops')
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    # Time compilation separately. The numbers in the CSV use a warmed kernel.
    dy, dx = ring_offsets(7, 1, 32)
    start = perf_counter()
    annular_mad_numba(np.ones((24, 24), np.float32), dy.copy(), dx.copy())
    warmup = perf_counter() - start
    images = args.results / 'baseline' / 'images'
    data = []
    for folder in sorted(images.iterdir()):
        if args.images and folder.name not in args.images:
            continue
        image = read_tiff(folder / 'Adaptive_Contrast_Scale.tif')
        if not args.full_ring_only:
            data.append(compare(image, 7, 1, 32, folder.name, 'whole_die'))
        data.append(compare(np.ascontiguousarray(image[:480, :640]), 7, 1, 0,
                            folder.name, 'top_left_crop'))
        print(data[-1:] if args.full_ring_only else data[-2:], flush=True)
    if not data:
        raise ValueError('No completed baseline images matched')
    save_csv(args.results / 'numpy_numba_comparison.csv', data)
    save_json(args.results / 'numpy_numba_environment.json', {
        'numba': numba.__version__, 'numpy': np.__version__,
        'numba_threads': args.threads, 'warmup_s': warmup,
    })


if __name__ == '__main__':
    main()
