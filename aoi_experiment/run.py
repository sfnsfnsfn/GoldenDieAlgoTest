"""Run the V2.0 AOI experiments on aligned TIFF files."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .core import Settings, fit_global, fixed_maps, reference_maps, robust_global, stack_statistics
from .local import adaptive_contrast, annular_statistics, golden_highpass_texture, local_photometry
from .local import significant
from .results import AssetStore, CANDIDATE_COLUMNS, candidate_products, save_csv, save_json


BASELINE = Settings()
ABLATIONS = {
    'p0_01_global_only': {'local': 'global'},
    'p0_02_local_gain_offset': {'local': 'gain_offset'},
    'p0_03_inspection_texture': {'texture': 'inspection_std'},
    'p0_03_golden_highpass_mad': {'texture': 'golden_highpass_mad'},
    'p0_04_annular_std': {'statistic': 'std'},
    'p0_05_structure_mad': {'statistic': 'structure'},
    'p0_06_fixed_only': {'fusion': 'fixed'},
    'p0_06_adaptive_only': {'fusion': 'adaptive'},
    'p0_06_intersection': {'fusion': 'and'},
    'p1_01_mean_center': {'center': 'mean'},
    'p1_02_minmax_envelope': {'envelope': 'minmax'},
    'p1_02_mad_envelope': {'envelope': 'mad'},
    'p1_03_morph_1': {'morph_radius': 1},
    'p1_03_morph_2': {'morph_radius': 2},
    'p1_04_asymmetric_width': {'width': 'asymmetric'},
    'p1_04_sigma_gradient_width': {'width': 'sigma_gradient'},
    'p1_05_model_16': {'sample_count': 16},
    'p2_01_ring_21': {'outer': 10},
    'p2_01_ring_31': {'outer': 15},
    'p2_02_inner_5': {'inner': 2},
    'p2_03_multiscale': {'multiscale': True},
    'p2_exact_annular_mad': {'ring_samples': 0},
    'v2_local_window_31': {'local_window': 31},
    'v2_local_window_61': {'local_window': 61},
    'v2_texture_window_11': {'texture_window': 11},
    'v2_connect_candidates': {'closing': True},
}
CONFIGS = {'baseline': BASELINE, **{
    name: replace(BASELINE, **overrides) for name, overrides in ABLATIONS.items()
}}


def tiffs(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.tif', '.tiff'))


def image_hash(path):
    with path.open('rb') as file:
        from hashlib import file_digest
        return file_digest(file, 'sha256').hexdigest()


def split_data(train_dir, test_dir):
    train, test = tiffs(train_dir), tiffs(test_dir)
    if not train or not test:
        raise ValueError('Both source folders must contain TIFF images')
    test_hash = {path: image_hash(path) for path in test}
    test_hashes = set(test_hash.values())
    test_names = {path.name.casefold() for path in test}
    train_hash = {path: image_hash(path) for path in train}
    excluded = {p for p in train if train_hash[p] in test_hashes or p.name.casefold() in test_names}
    eligible = sorted(set(train) - excluded, key=lambda p: sha256(p.name.encode()).digest())
    if len(eligible) < 20:
        raise ValueError('Need enough independent TIFFs for 16-image ablation and validation')
    anchor = next((p for p in eligible if p.name.startswith('6_6_')), eligible[0])
    eligible.remove(anchor)
    validation = eligible[:8]
    model = [anchor, *eligible[8:]]
    roles = {p: 'excluded_test_copy' for p in excluded}
    roles.update({p: role for group, role in (
        (validation, 'validation'), (model, 'model'), (test, 'test')) for p in group})
    if {train_hash[p] for p in model} & {train_hash[p] for p in validation}:
        raise ValueError('The selected model and validation sets contain duplicate TIFFs')
    manifest = [{'path': str(p.resolve()), 'sha256': digest, 'role': roles[p],
                 'anchor': p == anchor}
                for p, digest in {**train_hash, **test_hash}.items()]
    return model, validation, test, manifest


def read_image(path):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        if pixels.ndim != 2 or pixels.dtype.kind != 'u' or pixels.dtype.itemsize not in (1, 2):
            raise ValueError(f'Expected 8/16-bit grayscale TIFF: {path}')
        if image.mode == 'P':
            palette = np.asarray(image.getpalette(), dtype=np.uint8).reshape(-1, 3)
            mapped = palette[pixels]
            if not np.array_equal(mapped[..., 0], mapped[..., 1]) or not np.array_equal(
                    mapped[..., 1], mapped[..., 2]):
                raise ValueError(f'Expected a grayscale palette: {path}')
            return mapped[..., 0].copy()
        return pixels.copy()


def intensity_8bit(grab):
    if grab.dtype.itemsize == 1:
        return grab
    return grab.astype(np.float32) * np.float32(255 / 65535)


def model_key(cfg):
    return (cfg.center, cfg.envelope, cfg.sample_count, cfg.morph_radius, cfg.texture_window)


def prepare_models(output, model_paths, configs):
    """Model TIFFs are the only assets the inspection workers need from training."""
    print(f'Building Golden from {len(model_paths)} aligned images', flush=True)
    start = perf_counter()
    stack = np.stack([intensity_8bit(read_image(path)) for path in model_paths])
    anchor = stack[0]
    parameters = [fit_global(image, anchor) for image in stack]
    store = AssetStore()
    rows = []
    for path, (gain, offset) in zip(model_paths, parameters):
        rows.append({'path': str(path.resolve()), 'gain': gain, 'offset_dn8': offset})
    save_csv(output / 'model_photometry.csv', rows)
    orders = list(dict.fromkeys([0, *(cfg.sample_count for cfg in configs.values())]))
    written = {}
    for count in orders:
        size = count or len(stack)
        stats = stack_statistics(stack[:size], parameters[:size])
        for name, cfg in configs.items():
            if cfg.sample_count != count:
                continue
            folder = output / name / 'reference'
            key = model_key(cfg)
            if key not in written:
                maps = reference_maps(stats, cfg)
                store.maps(folder, maps)
                written[key] = folder
            else:
                link_tiffs(written[key], folder)
            if cfg.texture == 'golden_highpass_mad':
                texture = golden_highpass_texture(maps if folder == written[key] else
                                                  load_model(folder), cfg.texture_window)
                store.save(folder / 'Golden_Highpass_MAD.tif', texture)
            save_json(folder / 'model.json', {
                'anchor': str(model_paths[0]), 'image_count': size,
                'images': [str(p) for p in model_paths[:size]],
                'registration': 'input_coordinates_unchanged', 'parameters': asdict(cfg),
            })
    print(f'Golden assets written in {perf_counter() - start:.1f}s', flush=True)


def link_tiffs(source, destination):
    from os import link
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.glob('*.tif'):
        target = destination / path.name
        if not target.exists():
            link(path, target)


def load_model(folder):
    model = {}
    for path in folder.glob('*.tif'):
        with Image.open(path) as image:
            model[path.stem] = np.asarray(image)
    return model


def get_contrast_maps(inspection, model, cfg, baseline=None):
    if baseline is not None and (cfg.local, cfg.local_window) == (
            BASELINE.local, BASELINE.local_window):
        before = baseline['Residual_Before_Local_Correction']
        gain = baseline['Local_Gain_Map']
        offset = baseline['Local_Offset_Map']
        corrected = baseline['Residual_After_Local_Correction']
    else:
        before, gain, offset, corrected = local_photometry(inspection, model['Reference'], cfg)
    contrast = adaptive_contrast(corrected, model, cfg.width)
    return {'Residual_Before_Local_Correction': before, 'Local_Gain_Map': gain,
            'Local_Offset_Map': offset, 'Residual_After_Local_Correction': corrected,
            'Adaptive_Contrast_Scale': contrast}


def background_maps(contrast, model, cfg, floor, centers=None):
    background = annular_statistics(contrast, cfg.outer, cfg.inner, cfg.statistic,
                                    cfg.ring_samples, model, centers=centers)
    effective, score = significant(contrast, background, floor)
    return {**background, 'Background_Effective_Scale': effective,
            'Adaptive_Sensitivity_Scale': score}


def calibration_image(path, model_folder, cfg):
    model = load_model(model_folder)
    inspection, _, _ = robust_global(intensity_8bit(read_image(path)), model['Reference'])
    fixed = fixed_maps(inspection, model, cfg)['Fixed_Score']
    c_maps = get_contrast_maps(inspection, model, cfg)
    contrast = c_maps['Adaptive_Contrast_Scale']
    sample = np.s_[2::5, 3::5]
    sample_pixels = np.zeros(contrast.shape, dtype=bool)
    sample_pixels[sample] = True
    bg = annular_statistics(contrast, cfg.outer, cfg.inner, cfg.statistic,
                            cfg.ring_samples, centers=np.nonzero(sample_pixels))
    return (fixed[sample].ravel(), contrast[sample].ravel(),
            bg['Background_Location'][sample].ravel(), bg['Background_Raw_Scale'][sample].ravel(),
            model['Gradient_Magnitude'][sample].ravel())


def calibrate(output, validation, workers, cfg):
    print(f'Calibrating on {len(validation)} held-out images', flush=True)
    start = perf_counter()
    model_path = output / 'baseline' / 'reference'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(calibration_image, path, model_path, cfg) for path in validation]
        results = [future.result() for future in futures]
    fixed, contrast, center, scale, gradient = map(np.concatenate, zip(*results))
    flat = gradient <= 2
    floor = max(0.10, float(np.quantile(scale[flat] if flat.any() else scale, 0.25)))
    fixed_threshold = max(2.0, float(np.quantile(fixed, 0.999)))
    abs_contrast = np.abs(contrast)
    abs_z = np.abs(contrast - center) / np.maximum(scale, floor)
    # Hold thresholds constant across ablations. The validation exceedance target
    # is a proxy for review workload with unlabeled data.
    z_threshold = 3.0
    extreme = np.where(abs_z > z_threshold, abs_contrast, 0)
    contrast_threshold = max(0.75, float(np.quantile(extreme, 0.999)))
    thresholds = {'fixed': fixed_threshold, 'contrast': contrast_threshold,
                  'z': z_threshold, 'floor': floor}
    grid = []
    for z_gate in (3, 4, 5):
        for c_gate in (0.75, 1.0, contrast_threshold, 2.0, 3.0):
            flags = (abs_z > z_gate) & (abs_contrast > c_gate)
            grid.append({'z_threshold': z_gate, 'contrast_threshold': c_gate,
                         'sample_exceed_fraction': float(np.mean(flags)),
                         'fixed_exceed_fraction': float(np.mean(fixed > fixed_threshold))})
    save_csv(output / 'validation_threshold_grid.csv', grid)
    save_json(output / 'thresholds.json', {
        **thresholds, 'sample_pixels': int(fixed.size), 'validation_images': len(validation),
        'background_target_fraction_per_branch': 0.001, 'seconds': perf_counter() - start,
        'selection_data': 'validation_only', 'validation_stride': 5,
        'ring_samples': cfg.ring_samples,
    })
    print(f'Locked thresholds {thresholds} after {perf_counter() - start:.1f}s', flush=True)
    return thresholds


def adaptive_mask(contrast, score, thresholds):
    return ((np.abs(contrast) > thresholds['contrast']) &
            (np.abs(score) > thresholds['z']))


def inspection_run(name, grab, image, cfg, model, thresholds, baseline=None,
                   reuse_photometry=False, base_cfg=BASELINE, gate_evaluation=False,
                   generic_review=False):
    start = perf_counter()
    reuse_photometry = reuse_photometry and baseline is not None
    if not reuse_photometry:
        inspection, gain, offset = robust_global(image, model['Reference'])
    else:
        inspection, gain, offset = baseline['inspection'], baseline['gain'], baseline['offset']
    global_time = perf_counter()
    reuse_bounds = reuse_photometry and all(
        getattr(cfg, field) == getattr(base_cfg, field)
        for field in ('envelope', 'morph_radius', 'texture', 'texture_window'))
    fixed = baseline['fixed'] if reuse_bounds else fixed_maps(
        inspection, model, cfg, model.get('Golden_Highpass_MAD'))
    fixed_time = perf_counter()
    can_share_contrast = reuse_photometry and all(
        getattr(cfg, field) == getattr(base_cfg, field)
        for field in ('envelope', 'morph_radius', 'local', 'local_window', 'width'))
    if can_share_contrast:
        contrast_maps = baseline['contrast_maps']
    else:
        contrast_maps = get_contrast_maps(
            inspection, model, cfg, baseline['contrast_maps'] if reuse_photometry else None)
    local_time = perf_counter()
    contrast = contrast_maps['Adaptive_Contrast_Scale']
    fixed_mask = fixed['Fixed_Score'] > thresholds['fixed']
    evaluated = None
    centers = None
    if gate_evaluation:
        # The Adaptive test is an AND. Every pixel that can pass the contrast
        # gate still gets its complete ring; Fixed and closing pixels need Z for metadata.
        evaluated = fixed_mask | (np.abs(contrast) > thresholds['contrast'])
        if cfg.closing:
            evaluated = cv2.dilate(evaluated.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
        centers = np.nonzero(evaluated)
    can_share_background = can_share_contrast and all(
        getattr(cfg, field) == getattr(base_cfg, field)
        for field in ('statistic', 'outer', 'inner', 'ring_samples')
    ) and not (cfg.statistic == 'structure' and cfg.texture_window != base_cfg.texture_window)
    bg = (baseline['bg'] if can_share_background else
          background_maps(contrast, model, cfg, thresholds['floor'], centers))
    score = bg['Adaptive_Sensitivity_Scale']
    adaptive = adaptive_mask(contrast, score, thresholds)
    extra = {}
    if cfg.multiscale:
        for radius in (10, 15):
            alternate = background_maps(contrast, model, replace(cfg, outer=radius),
                                        thresholds['floor'], centers)
            response = alternate['Adaptive_Sensitivity_Scale']
            alternate_mask = adaptive_mask(contrast, response, thresholds)
            adaptive |= alternate_mask
            score = np.where(np.abs(response) > np.abs(score), response, score)
            extra.update({f'{key}_Ring_{radius * 2 + 1}': value
                          for key, value in alternate.items()})
            extra[f'Adaptive_Defects_Ring_{radius * 2 + 1}'] = alternate_mask.astype(np.uint8) * 255
        extra['Adaptive_Sensitivity_Peak_Over_Scales'] = score
    statistics_time = perf_counter()
    final, rows, overlay = candidate_products(
        grab if grab.dtype.itemsize == 1 else np.rint(image).astype(np.uint8),
        fixed_mask, adaptive, fixed['Fixed_Contrast'], contrast, score, cfg.fusion, cfg.closing,
        contrast_maps['Residual_Before_Local_Correction'], rank_by_area=generic_review)
    fixed_count = cv2.connectedComponents(fixed_mask.astype(np.uint8), connectivity=8)[0] - 1
    adaptive_count = cv2.connectedComponents(adaptive.astype(np.uint8), connectivity=8)[0] - 1
    if cfg.closing:
        extra['Pre_Closing_Defects'] = (fixed_mask | adaptive).astype(np.uint8) * 255
    end = perf_counter()
    summary = {'experiment': name, 'gain': gain, 'offset_dn8': offset,
               'candidate_count': len(rows), 'fixed_pixels': int(fixed_mask.sum()),
               'fixed_candidate_count': fixed_count, 'adaptive_candidate_count': adaptive_count,
               'adaptive_pixels': int(adaptive.sum()), 'final_pixels': int(np.count_nonzero(final)),
               'both_pixels': int(np.count_nonzero(fixed_mask & adaptive)),
               'dark_candidates': sum(row['polarity'] == 'dark' for row in rows),
               'elongated_dark_candidates': sum(
                   1 for row in rows if row['polarity'] == 'dark' and row['length'] >= 8
                   and row['aspect_ratio'] >= 3),
               'global_s': global_time - start, 'fixed_s': fixed_time - global_time,
               'local_s': local_time - fixed_time, 'background_s': statistics_time - local_time,
               'postprocess_s': end - statistics_time, 'compute_s': end - start}
    maps = {'Grab': grab, 'Inspection': inspection, **fixed, **contrast_maps, **bg, **extra,
            'Fixed_Defects': fixed_mask.astype(np.uint8) * 255,
            'Adaptive_Defects': adaptive.astype(np.uint8) * 255,
            'Final_Defects': final, 'Defect_Overlay': overlay}
    if evaluated is not None:
        for key in (*bg, *extra):
            if maps[key].dtype == np.float32:
                maps[key] = np.where(evaluated, maps[key], np.float32(np.nan))
        maps['Adaptive_Evaluated'] = evaluated.astype(np.uint8) * 255
    cache = {'inspection': inspection, 'gain': gain, 'offset': offset, 'fixed': fixed,
             'contrast_maps': contrast_maps, 'bg': bg}
    return maps, rows, summary, cache


def inspect_image(path, output, configs, thresholds, strict=False, full_diagnostics=False):
    cv2.setNumThreads(2)
    grab = read_image(path)
    image = intensity_8bit(grab)
    model = load_model(output / 'baseline' / 'reference')
    baseline = None
    store = AssetStore()
    summaries = []
    last_name = 'baseline'
    active_model = model
    base_cfg = configs['baseline']
    for name, cfg in configs.items():
        folder = output / name / 'images' / path.stem
        if model_key(cfg) == model_key(base_cfg):
            active_model = model
        elif model_key(cfg) != model_key(configs[last_name]):
            active_model = load_model(output / name / 'reference')
        last_name = name
        if cfg.texture == 'golden_highpass_mad':
            with Image.open(output / name / 'reference' / 'Golden_Highpass_MAD.tif') as tiff:
                active_model = {**active_model, 'Golden_Highpass_MAD': np.asarray(tiff)}
        elif 'Golden_Highpass_MAD' in active_model:
            active_model = {k: v for k, v in active_model.items() if k != 'Golden_Highpass_MAD'}
        reuse = (cfg.center, cfg.sample_count) == (base_cfg.center, base_cfg.sample_count)
        maps, rows, summary, cache = inspection_run(
            name, grab, image, cfg, active_model, thresholds, baseline, reuse, base_cfg,
            gate_evaluation=strict and name != 'baseline' and not full_diagnostics,
            generic_review=strict)
        if name == 'baseline':
            baseline = cache
        start_write = perf_counter()
        store.maps(folder, maps)
        save_csv(folder / 'candidates.csv', rows, CANDIDATE_COLUMNS)
        summary.update(image=path.name, write_s=perf_counter() - start_write)
        save_json(folder / 'metrics.json', summary)
        summaries.append(summary)
        print(f'{path.stem}  {name}  {len(rows)} candidates  '
              f'{summary["compute_s"]:.1f}s compute, {summary["write_s"]:.1f}s write', flush=True)
        del maps, rows, cache
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path('img_all'))
    parser.add_argument('--test', type=Path, default=Path('detect_test'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--experiments', nargs='+', choices=ABLATIONS)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--prepared', type=Path, help='Reuse models and thresholds from preparation')
    parser.add_argument('--strict-v2', action='store_true', help='Use every valid pixel in every ring')
    parser.add_argument('--full-diagnostics', action='store_true',
                        help='With --strict-v2, also evaluate Z outside candidate gates in ablations')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    configs = CONFIGS if args.experiments is None else {
        name: CONFIGS[name] for name in ['baseline', *args.experiments]
    }
    if args.strict_v2:
        configs = {name: replace(cfg, ring_samples=0) for name, cfg in configs.items()
                   if name != 'p2_exact_annular_mad'}
    model, validation, tests, manifest = split_data(args.train, args.test)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_csv(output / 'split_manifest.csv', manifest)
    save_json(output / 'experiments.json', {name: asdict(cfg) for name, cfg in configs.items()})
    save_json(output / 'environment.json', {
        'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__,
        'shape_policy': 'full_frame', 'intensity_policy': '16-bit fixed scale to 8-bit DN',
        'strict_v2': args.strict_v2,
        'background_diagnostics': ('full_baseline_and_candidate_centers_in_ablations'
                                   if args.strict_v2 and not args.full_diagnostics else 'full_frame'),
    })
    if args.prepared:
        from shutil import copy2
        prepared = args.prepared.resolve()
        if (output / 'split_manifest.csv').read_bytes() != (prepared / 'split_manifest.csv').read_bytes():
            raise ValueError('Prepared input manifest differs from the current split')
        previous = json.loads((prepared / 'experiments.json').read_text(encoding='utf-8'))
        for name in configs:
            if previous.get(name) != asdict(configs[name]):
                raise ValueError(f'Prepared parameters differ for {name}')
            source = prepared / name / 'reference'
            destination = output / name / 'reference'
            link_tiffs(source, destination)
            copy2(source / 'model.json', destination / 'model.json')
        for name in ('model_photometry.csv', 'thresholds.json', 'validation_threshold_grid.csv'):
            copy2(prepared / name, output / name)
        thresholds = json.loads((output / 'thresholds.json').read_text(encoding='utf-8'))
    else:
        cv2.setNumThreads(2)
        prepare_models(output, model, configs)
        thresholds = calibrate(output, validation, args.workers, configs['baseline'])
    if args.prepare_only:
        return
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(inspect_image, path, output, configs, thresholds,
                               args.strict_v2, args.full_diagnostics) for path in tests]
        for future in as_completed(futures):
            rows.extend(future.result())
    save_csv(output / 'benchmark_summary.csv', sorted(rows, key=lambda x: (x['experiment'], x['image'])))
    print(f'Completed {len(rows)} inspections at {output}', flush=True)


if __name__ == '__main__':
    main()
