"""Verify produced TIFFs, data isolation, and the manually located review region."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from .results import read_tiff, save_csv, save_json, write_tiff


REFERENCE = {
    'Reference', 'Reference_Minimum', 'Reference_Maximum', 'Sigma_Reference',
    'W_Reference', 'W_Reference_Bright', 'W_Reference_Dark', 'Texture_Scale',
    'Gradient_Magnitude', 'Gradient_Orientation', 'Reference_Zone',
}
DIAGNOSTICS = {
    'Grab', 'Inspection', 'Fixed_Contrast', 'Fixed_Sensitivity', 'Fixed_Texture_Scale',
    'Fixed_Score', 'Residual_Before_Local_Correction', 'Residual_After_Local_Correction',
    'Local_Gain_Map', 'Local_Offset_Map', 'Adaptive_Contrast_Scale',
    'Adaptive_Sensitivity_Scale', 'Background_Location', 'Background_Raw_Scale',
    'Background_Effective_Scale', 'Background_Support', 'Background_Fallback',
    'Fixed_Defects', 'Adaptive_Defects', 'Final_Defects', 'Defect_Overlay',
}


def rows_in(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def paths_present(folder, names):
    actual = {path.stem for path in folder.glob('*.tif')}
    missing = names - actual
    if missing:
        raise ValueError(f'{folder}: missing TIFFs {sorted(missing)}')


def check_encoding(path):
    with Image.open(path) as image:
        if image.tag_v2.get(259) != 5:
            raise ValueError(f'{path}: TIFF compression is not LZW')
        name = path.stem
        integer = (name in {'Grab', 'Reference_Zone', 'Defect_Overlay', 'Adaptive_Evaluated'}
                   or 'Defects' in name)
        if not integer:
            if (image.mode != 'F' or image.tag_v2.get(258) != (32,)
                    or image.tag_v2.get(339) != (3,)):
                raise ValueError(f'{path}: expected 32-bit IEEE float pixels')
        elif name == 'Defect_Overlay' and image.mode != 'RGB':
            raise ValueError(f'{path}: expected RGB overlay')
        return image.mode, image.size


def check_overlay(mask, overlay, folder):
    if overlay.shape != (*mask.shape, 3):
        raise ValueError(f'{folder}: overlay shape differs from final mask')
    red = (overlay[..., 0] == 255) & (overlay[..., 1] == 48) & (overlay[..., 2] == 48)
    if np.any(red & (mask == 0)) or (np.any(mask) and not np.any(red)):
        raise ValueError(f'{folder}: red overlay pixels do not correspond to the mask')


def verify_products(folder, fusion, closing, expected_size, expected_counts):
    fixed = read_tiff(folder / 'Fixed_Defects.tif') != 0
    adaptive = read_tiff(folder / 'Adaptive_Defects.tif') != 0
    mask = read_tiff(folder / 'Final_Defects.tif')
    if mask.shape[::-1] != expected_size or np.any((mask != 0) & (mask != 255)):
        raise ValueError(f'{folder}: invalid binary mask')
    overlay = read_tiff(folder / 'Defect_Overlay.tif')
    check_overlay(mask, overlay, folder)
    raw = {'or': fixed | adaptive, 'and': fixed & adaptive,
           'fixed': fixed, 'adaptive': adaptive}[fusion]
    if closing:
        if np.any(raw & (mask == 0)):
            raise ValueError(f'{folder}: closing discarded input candidate pixels')
    elif not np.array_equal(raw, mask != 0):
        raise ValueError(f'{folder}: final mask differs from configured fusion')
    if (np.count_nonzero(mask) != int(expected_counts['final_pixels'])
            or len(rows_in(folder / 'candidates.csv')) != int(expected_counts['candidate_count'])):
        raise ValueError(f'{folder}: candidate table or pixel count differs from summary')


def verify_v2_gates(folder, cfg, thresholds, sparse):
    contrast = read_tiff(folder / 'Adaptive_Contrast_Scale.tif')
    score_name = ('Adaptive_Sensitivity_Peak_Over_Scales' if cfg['multiscale']
                  else 'Adaptive_Sensitivity_Scale')
    score = read_tiff(folder / f'{score_name}.tif')
    fixed_score = read_tiff(folder / 'Fixed_Score.tif')
    contrast_gate = np.abs(contrast) > thresholds['contrast']
    if sparse:
        evaluated = read_tiff(folder / 'Adaptive_Evaluated.tif') != 0
        if np.any((contrast_gate | (fixed_score > thresholds['fixed'])) & ~evaluated):
            raise ValueError(f'{folder}: an eligible pixel has no full-ring estimate')
        if np.any(np.isfinite(score[~evaluated])):
            raise ValueError(f'{folder}: values outside the evaluated region must be missing')
    if not np.array_equal(contrast_gate & (np.abs(score) > thresholds['z']),
                          read_tiff(folder / 'Adaptive_Defects.tif') != 0):
        raise ValueError(f'{folder}: Adaptive mask disagrees with the V2 dual threshold')
    if not np.array_equal(fixed_score > thresholds['fixed'],
                          read_tiff(folder / 'Fixed_Defects.tif') != 0):
        raise ValueError(f'{folder}: Fixed mask disagrees with the V2 threshold')


def verify_inspection(folder, cfg, size, counts, thresholds, sparse):
    paths_present(folder, DIAGNOSTICS)
    verify_products(folder, cfg['fusion'], cfg['closing'], size, counts)
    if thresholds is not None:
        verify_v2_gates(folder, cfg, thresholds, sparse)


def export_review_region(output, source, bbox, configs):
    x, y, w, h = bbox
    roi = np.s_[y:y + h, x:x + w]
    folder = output / 'screenshot_review'
    rows = []
    for name in configs:
        input_folder = output / name / 'images' / source
        mask = read_tiff(input_folder / 'Final_Defects.tif')[roi]
        rows.append({'experiment': name, 'pixels_in_review_window': int(np.count_nonzero(mask))})
        if name == 'baseline':
            write_tiff(folder / 'baseline' / 'Final_Defects.tif', mask)
            overlay = read_tiff(input_folder / 'Defect_Overlay.tif')
            write_tiff(folder / 'baseline' / 'Defect_Overlay.tif', overlay[roi])
    line = output / 'crack_review' / source
    if line.exists():
        for name in ('Final_Defects', 'Defect_Overlay'):
            pixels = read_tiff(line / f'{name}.tif')[roi]
            write_tiff(folder / 'directional' / f'{name}.tif', pixels)
        rows.append({'experiment': 'directional',
                     'pixels_in_review_window': int(np.count_nonzero(
                         read_tiff(line / 'Final_Defects.tif')[roi]))})
    save_csv(folder / 'candidate_pixels.csv', rows)
    save_json(folder / 'region.json', {'image_stem': source, 'x': x, 'y': y,
              'width': w, 'height': h, 'interpretation': 'visual review window, not pixel GT'})


def verify_crack_review(output, tests):
    root = output / 'crack_review'
    if not (root / 'summary.csv').exists():
        return 0
    counts = {row['image']: row for row in rows_in(root / 'summary.csv')}
    for source in tests:
        folder = root / source.stem
        paths_present(folder, {'Dark_Line_Score', 'Dark_Line_Angle_Deg', 'Dark_Line_Length',
                               'Dark_Line_Seed_Defects', 'Final_Defects', 'Defect_Overlay'})
        mask = read_tiff(folder / 'Final_Defects.tif')
        strong = read_tiff(folder / 'Dark_Line_Seed_Defects.tif')
        overlay = read_tiff(folder / 'Defect_Overlay.tif')
        check_overlay(mask, overlay, folder)
        if np.any((strong != 0) & (mask == 0)):
            raise ValueError(f'{folder}: invalid crack mask, overlay, or strong seeds')
        if (len(rows_in(folder / 'candidates.csv')) != int(counts[source.name]['directional_candidates'])
                or np.count_nonzero(mask) != int(counts[source.name]['directional_pixels'])):
            raise ValueError(f'{folder}: crack candidate counts differ from the summary')
    return len(counts)


def summarize_experiments(output, summary, configs):
    aggregate = []
    for name in configs:
        rows = [row for row in summary if row['experiment'] == name]
        aggregate.append({
            'experiment': name, 'images': len(rows),
            'candidate_count': sum(int(row['candidate_count']) for row in rows),
            'elongated_dark_candidates': sum(int(row['elongated_dark_candidates']) for row in rows),
            'fixed_pixels': sum(int(row['fixed_pixels']) for row in rows),
            'adaptive_pixels': sum(int(row['adaptive_pixels']) for row in rows),
            'both_pixels': sum(int(row['both_pixels']) for row in rows),
            'final_pixels': sum(int(row['final_pixels']) for row in rows),
            'median_compute_s': round(median(float(row['compute_s']) for row in rows), 3),
            'median_write_s': round(median(float(row['write_s']) for row in rows), 3),
        })
    save_csv(output / 'experiment_comparison.csv', aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--review-image')
    parser.add_argument('--review-bbox', nargs=4, type=int)
    args = parser.parse_args()
    output = args.output
    configs = json.loads((output / 'experiments.json').read_text(encoding='utf-8'))
    environment = json.loads((output / 'environment.json').read_text(encoding='utf-8'))
    thresholds = json.loads((output / 'thresholds.json').read_text(encoding='utf-8'))
    strict = environment.get('strict_v2', False)
    sparse = (environment.get('background_diagnostics') ==
              'full_baseline_and_candidate_centers_in_ablations')
    if strict and (any(cfg['ring_samples'] != 0 for cfg in configs.values())
                   or thresholds.get('ring_samples') != 0
                   or thresholds.get('selection_data') != 'validation_only'
                   or (output / 'crack_review').exists() or (output / 'screenshot_review').exists()
                   or args.review_image or args.review_bbox):
        raise ValueError('Strict V2 requires full rings, validation-only thresholds, and a clean output')
    split = rows_in(output / 'split_manifest.csv')
    hashes = {role: {r['sha256'] for r in split if r['role'] == role}
              for role in ('model', 'validation', 'test')}
    if any(hashes[a] & hashes[b] for a, b in (
            ('model', 'validation'), ('model', 'test'), ('validation', 'test'))):
        raise ValueError('Data split has leaked identical TIFF files across roles')
    summary = rows_in(output / 'benchmark_summary.csv')
    counts = {(r['experiment'], r['image']): r for r in summary}
    tests = [Path(r['path']) for r in split if r['role'] == 'test']
    if len(counts) != len(summary) or len(summary) != len(configs) * len(tests):
        raise ValueError('Experiment and image coverage is incomplete')
    checks = []
    sizes = {}
    for path in tests:
        with Image.open(path) as source:
            sizes[path.name] = source.size
    for name, cfg in configs.items():
        reference = output / name / 'reference'
        paths_present(reference, REFERENCE)
        metadata = json.loads((reference / 'model.json').read_text(encoding='utf-8'))
        model_paths = {Path(row['path']).resolve() for row in split if row['role'] == 'model'}
        model_images = {Path(path).resolve() for path in metadata['images']}
        if (not model_images <= model_paths or len(model_images) != metadata['image_count']
                or metadata['parameters'] != cfg):
            raise ValueError(f'{reference}: model assets disagree with split or configuration')
        for path in tests:
            folder = output / name / 'images' / path.stem
            checks.append((folder, cfg, sizes[path.name], counts[name, path.name],
                           thresholds if strict else None, sparse and name != 'baseline'))
    with ThreadPoolExecutor(max_workers=3 if strict else 1) as pool:
        for index, _ in enumerate(pool.map(lambda args: verify_inspection(*args), checks), 1):
            if index % 25 == 0:
                print(f'Verified {index}/{len(checks)} inspections', flush=True)
    verified_review = verify_crack_review(output, tests)
    if args.review_image and args.review_bbox:
        export_review_region(output, args.review_image, args.review_bbox, configs)
    tiff_modes = Counter()
    for path in output.rglob('*.tif'):
        mode, _ = check_encoding(path)
        tiff_modes[mode] += 1
    audit = {'split': dict(Counter(row['role'] for row in split)),
             'experiment_count': len(configs), 'inspection_count': len(counts),
             'strict_v2_full_ring': strict,
             'verified_v2_threshold_decisions': len(counts) if strict else 0,
             'crack_review_inspections': verified_review,
             'verified_lzw_tiffs': sum(tiff_modes.values()), 'tiff_modes': dict(tiff_modes)}
    memory_sample = output / 'worker_memory_snapshots.csv'
    if memory_sample.exists():
        audit['max_observed_worker_peak_resident_bytes'] = max(
            int(row['PeakWorkingSet64']) for row in rows_in(memory_sample))
    summarize_experiments(output, summary, configs)
    save_json(output / 'output_validation.json', audit)
    print(audit, flush=True)


if __name__ == '__main__':
    main()
