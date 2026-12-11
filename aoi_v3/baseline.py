"""Check the frozen V2 assets through the original, unchanged detector."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path

import cv2
import numpy as np

from aoi_experiment.core import Settings
from aoi_experiment.results import read_tiff, save_csv, save_json
from aoi_experiment.run import inspection_run, intensity_8bit, load_model, read_image


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def frozen_v2(source):
    cfg = read_json(source/'experiments.json')['baseline']
    thresholds = read_json(source/'thresholds.json')
    metadata = read_json(source/'baseline/reference/model.json')
    if cfg != metadata['parameters'] or cfg['ring_samples'] != 0:
        raise ValueError('Frozen V2 model metadata does not match its strict baseline')
    if thresholds['selection_data'] != 'validation_only' or thresholds['ring_samples'] != 0:
        raise ValueError('Frozen V2 thresholds were not calibrated for the full-ring baseline')
    with (source/'split_manifest.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row['role'] != 'excluded_test_copy' and digest(Path(row['path'])) != row['sha256']:
            raise ValueError(f'Input differs from V2 manifest: {row["path"]}')
    return Settings(**cfg), thresholds, rows


def verify_one(source, input_path, cfg, thresholds):
    cv2.setNumThreads(2)
    model = load_model(source/'baseline/reference')
    grab = read_image(input_path)
    maps, rows, _, _ = inspection_run('baseline', grab, intensity_8bit(grab),
                                     cfg, model, thresholds, generic_review=True)
    expected = source/'baseline/images'/input_path.stem
    mismatches = [name for name, values in maps.items() if not np.array_equal(
        values, read_tiff(expected/f'{name}.tif'), equal_nan=True)]
    if mismatches:
        raise ValueError(f'{input_path.name}: V2 mismatch in {mismatches}')
    print(f'{input_path.name}: {len(maps)} saved maps are pixel-identical', flush=True)
    return {'image': input_path.name, 'maps': len(maps), 'candidates': len(rows),
            'all_maps_exact': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cfg, thresholds, split = frozen_v2(args.v2)
    tests = [Path(row['path']) for row in split if row['role'] == 'test']
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(verify_one, args.v2, path, cfg, thresholds) for path in tests]
        rows = [future.result() for future in futures]
    save_csv(args.output/'verification'/'v2_equivalence.csv', rows)
    save_json(args.output/'verification'/'v2_equivalence_source.json', {
        str(path): digest(path) for path in (
            args.v2/'experiments.json', args.v2/'thresholds.json', args.v2/'split_manifest.csv',
            *sorted((args.v2/'baseline/reference').glob('*.tif')))})


if __name__ == '__main__':
    main()
