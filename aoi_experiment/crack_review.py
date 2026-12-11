"""Supplemental directional dark-line candidates for manual crack review."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .core import robust_global
from .run import BASELINE, get_contrast_maps, intensity_8bit, load_model, read_image
from .results import AssetStore, CANDIDATE_COLUMNS, candidate_products, read_tiff, save_csv, save_json


def line_kernel(length, angle, flank):
    """Average a line using bilinear splats at integer distances along its axis."""
    radius = length // 2 + 4
    axis = np.arange(-(length // 2), length // 2 + 1)
    x = radius + axis * np.cos(angle) - flank * np.sin(angle)
    y = radius + axis * np.sin(angle) + flank * np.cos(angle)
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            np.add.at(kernel, (y0 + dy, x0 + dx), wx * wy / length)
    return kernel


def dark_line_response(contrast):
    """Score a dark center line only when both parallel flank means are brighter."""
    best = np.zeros_like(contrast)
    angle_map = np.zeros_like(contrast)
    length_map = np.zeros_like(contrast)
    for length in (15, 27):
        for degrees in range(0, 180, 15):
            angle = np.deg2rad(degrees)
            center = line_kernel(length, angle, 0)
            flank_left = line_kernel(length, angle, -3)
            flank_right = line_kernel(length, angle, 3)
            left = cv2.filter2D(contrast, cv2.CV_32F, flank_left - center,
                                borderType=cv2.BORDER_REPLICATE)
            right = cv2.filter2D(contrast, cv2.CV_32F, flank_right - center,
                                 borderType=cv2.BORDER_REPLICATE)
            score = np.minimum(left, right)
            improved = score > best
            best[improved], angle_map[improved], length_map[improved] = (
                score[improved], degrees, length)
    # A negative center pixel keeps the result mask on actual dark evidence.
    best[contrast >= -0.5] = 0
    return best, angle_map, length_map


def track_dark_lines(scores, threshold):
    """Keep weaker pixels when they connect to a strong dark-line seed."""
    seeds = scores > threshold
    weak = scores > 0.6 * threshold
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    seeded = np.bincount(labels[seeds], minlength=count) > 0
    return seeds, seeded[labels]


def validate_one(path, model_folder):
    cv2.setNumThreads(2)
    model = load_model(model_folder)
    image = intensity_8bit(read_image(path))
    inspection, _, _ = robust_global(image, model['Reference'])
    data = get_contrast_maps(inspection, model, BASELINE)
    response, _, _ = dark_line_response(data['Adaptive_Contrast_Scale'])
    return response[2::5, 3::5].ravel().copy()


def review_one(path, results, threshold):
    cv2.setNumThreads(2)
    start = perf_counter()
    baseline = results / 'baseline' / 'images' / path.stem
    target = results / 'crack_review' / path.stem
    grab = read_tiff(baseline / 'Grab.tif')
    contrast = read_tiff(baseline / 'Adaptive_Contrast_Scale.tif')
    scores, angles, lengths = dark_line_response(contrast)
    seeds, line_mask = track_dark_lines(scores, threshold)
    base = read_tiff(baseline / 'Final_Defects.tif') != 0
    mask, candidates, overlay = candidate_products(
        grab if grab.dtype.itemsize == 1 else np.rint(intensity_8bit(grab)).astype(np.uint8),
        np.zeros_like(base), line_mask, np.zeros_like(scores), contrast, scores, residual=contrast)
    store = AssetStore()
    store.maps(target, {'Dark_Line_Score': scores, 'Dark_Line_Angle_Deg': angles,
                        'Dark_Line_Length': lengths, 'Dark_Line_Seed_Defects':
                        seeds.astype(np.uint8) * 255, 'Final_Defects': mask,
                        'Defect_Overlay': overlay})
    save_csv(target / 'candidates.csv', candidates, CANDIDATE_COLUMNS)
    return {'image': path.name, 'directional_candidates': len(candidates),
            'strong_seed_pixels': int(seeds.sum()),
            'directional_pixels': int(line_mask.sum()), 'overlap_with_baseline_pixels': int(
                np.count_nonzero(line_mask & base)), 'seconds': perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--calibrate-only', action='store_true')
    phase.add_argument('--use-calibration', action='store_true')
    args = parser.parse_args()
    results = args.results.resolve()
    with (results / 'split_manifest.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    validation = [Path(row['path']) for row in rows if row['role'] == 'validation']
    tests = [Path(row['path']) for row in rows if row['role'] == 'test']
    reference = results / 'baseline' / 'reference'
    settings_path = results / 'crack_review' / 'settings.json'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.use_calibration:
            threshold = json.loads(settings_path.read_text(encoding='utf-8'))['threshold']
        else:
            responses = [pool.submit(validate_one, path, reference) for path in validation]
            values = np.concatenate([future.result() for future in responses])
            threshold = max(0.5, float(np.quantile(values, 0.995)))
            save_json(settings_path, {
                'threshold': threshold, 'validation_pixels': len(values), 'lengths_px': [15, 27],
                'angle_step_degrees': 15, 'flank_distance_px': 3,
                'target_background_exceed_fraction': 0.005, 'selected_on': 'validation_only',
            })
        print(f'Dark-line cutoff: {threshold:.4f}', flush=True)
        if args.calibrate_only:
            return
        settings = json.loads(settings_path.read_text(encoding='utf-8'))
        settings['connected_low_threshold'] = 0.6 * threshold
        save_json(settings_path, settings)
        jobs = [pool.submit(review_one, path, results, threshold) for path in tests]
        summaries = [future.result() for future in jobs]
    save_csv(results / 'crack_review' / 'summary.csv', summaries)
    for row in summaries:
        print(row, flush=True)


if __name__ == '__main__':
    main()
