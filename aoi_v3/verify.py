"""Audit V3 masks, frozen inputs and LZW TIFFs, then write the comparison report."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from aoi_experiment.core import Settings, reference_maps
from aoi_experiment.results import read_tiff, save_csv, save_json
from aoi_experiment.verify import check_overlay
from .baseline import digest, read_json
from .detector import region_masks
from .geometry import envelope
from .naming import BASELINE, BILINEAR, GAUSSIAN_TEXTURE, HARD_RING, SOFT_RING
from .run import load_csv
from .report import write_report
from .statistics import kernel_for
from .synthetic import render, cases
from .selection import get_bounds, initial_mesh, region_metrics


def validate_map(path):
    with Image.open(path) as image:
        if image.tag_v2.get(259) != 5:
            raise ValueError(f'Not LZW: {path}')
        if image.mode == 'F' and (image.tag_v2.get(258) != (32,)
                                  or image.tag_v2.get(339) != (3,)):
            raise ValueError(f'Not float32: {path}')
        mask_names = {'Grab','Valid','Reference_Zone','Adaptive_Evaluated',
                      'Background_Valid','Geometry_Valid'}
        expected = ('RGB' if path.stem == 'Defect_Overlay' else
                    'L' if path.stem in mask_names or path.stem.endswith('_Defects') else 'F')
        if image.mode != expected:
            raise ValueError(f'{path}: expected TIFF mode {expected}, got {image.mode}')
        return image.mode


def check_real(root, row, thresholds, source, regions=None):
    experiment, image, regime = (row['experiment_id'],row['image'],row['threshold_mode'])
    stem = Path(image).stem
    diag = root/'real'/'statistics'/experiment/stem
    location = root/'real'/'combined'/experiment/stem/regime
    t = thresholds['frozen_v2'] if regime=='frozen' else thresholds['recalibrated'][experiment]
    ca = read_tiff(diag/'Adaptive_Contrast_Scale.tif')
    z = read_tiff(diag/'Adaptive_Sensitivity_Scale.tif')
    evaluated = read_tiff(diag/'Adaptive_Evaluated.tif') != 0
    if np.any(np.isfinite(z[~evaluated])) or np.any((np.abs(ca)>t['contrast']) & ~evaluated):
        raise ValueError(f'Incomplete Z coverage of eligible pixels: {location}')
    fixed = read_tiff(location/'Fixed_Defects.tif') != 0
    contrast_f = read_tiff(diag/'Fixed_Contrast.tif')
    sensitivity = read_tiff(diag/'Fixed_Sensitivity.tif')
    if not np.array_equal(fixed,np.abs(contrast_f)*sensitivity > t['fixed']):
        raise ValueError(f'Fixed threshold disagrees: {location}')
    adapt = read_tiff(location/'Adaptive_Defects.tif') != 0
    final = read_tiff(location/'Final_Defects.tif')
    overlay = read_tiff(location/'Defect_Overlay.tif')
    if not np.array_equal(adapt,(np.abs(ca)>t['contrast']) & (np.abs(z)>t['z'])):
        raise ValueError(f'Adaptive thresholds disagree: {location}')
    if not np.array_equal(final != 0,fixed|adapt):
        raise ValueError(f'Fusion differs from V2 OR: {location}')
    check_overlay(final,overlay,location)
    if len(load_csv(location/'candidates.csv')) != int(row['candidate_count']):
        raise ValueError(f'Candidate count differs: {location}')
    if (experiment,regime)==(BASELINE,'frozen'):
        old = source/'baseline/images'/stem
        for name,new in (('Fixed_Defects',fixed),('Adaptive_Defects',adapt),
                         ('Final_Defects',final!=0)):
            if not np.array_equal(new,read_tiff(old/f'{name}.tif') != 0):
                raise ValueError(f'V2 baseline diverged: {image} {name}')
    if regions is None:
        return []
    return [{'experiment':experiment,'image':image,'threshold_mode':regime,'region':name,
             'region_pixels':int(np.count_nonzero(mask)),
             'fixed_only_pixels':int(np.count_nonzero(fixed & ~adapt & mask)),
             'adaptive_only_pixels':int(np.count_nonzero(adapt & ~fixed & mask)),
             'both_pixels':int(np.count_nonzero(fixed & adapt & mask)),
             'union_pixels':int(np.count_nonzero((fixed|adapt)&mask))}
            for name,mask in regions.items()]


def check_bounds(root):
    reference = read_tiff(root/'models'/'reference'/'Reference.tif')
    for key in read_json(root/'config'/'model_manifest.json'):
        folder = root/'models'/'envelope'/key
        low, high, lo, hi = [read_tiff(folder/f'{name}.tif') for name in ('L','U','Lg','Ug')]
        valid = read_tiff(folder/'Valid.tif') != 0
        if not (np.all(lo<=low) and np.all(low<=reference) and
                np.all(reference<=high) and np.all(high<=hi)):
            raise ValueError(f'Containment error: {key}')
        if np.any((low!=lo)[~valid]) or np.any((high!=hi)[~valid]):
            raise ValueError(f'Invalid locations did not fall back: {key}')


def diagnostics(root):
    rows = []
    for mode,sigma,inner in ((GAUSSIAN_TEXTURE,1.5,0),(GAUSSIAN_TEXTURE,2.,0),
                             (SOFT_RING,4.,0),(HARD_RING,4.,1.5),
                             (HARD_RING,4.,2.),(HARD_RING,4.,3.)):
        k,_ = kernel_for(mode,sigma=sigma,inner=inner)
        y,x = np.indices(k.shape)
        r2 = (x-k.shape[1]//2)**2+(y-k.shape[0]//2)**2
        shells = [k[r2==radius] for radius in (1,25,50) if np.any(r2==radius)]
        rows.append({'kernel':mode,'sigma':sigma,'inner':inner,'radius_moment':float((k*r2).sum()),
                     'effective_n_at_full_support':float(1/np.square(k).sum()),
                     'mass_radius_le_2':float(k[r2<=4].sum()),
                     'max_same_radius_variation':float(max(np.ptp(s) for s in shells))})
    save_csv(root/'tables'/'kernel_diagnostics.csv',rows)
    selected = read_json(root/'config'/'selection.json')['bilinear_envelope']
    radius = read_json(root/'config'/'model_manifest.json')[selected]['parameters']['rho']
    rows = []
    for case in (item for item in cases() if item.split=='locked' and item.domain=='sampled'
                 and item.size==1 and item.polarity==1):
        ref,*_ = render(case)
        mask = np.ones(ref.shape,bool)
        bounds = {n:envelope(ref,ref-2,ref+2,mask,BILINEAR,radius,angles=n) for n in (16,32,64)}
        for coarse,fine in ((16,32),(32,64)):
            a,b = bounds[coarse], bounds[fine]
            diff = np.maximum(np.abs(a.low-b.low),np.abs(a.high-b.high))[a.valid&b.valid]
            rows.append({'pattern':case.pattern,'radius_px':radius,'coarse':coarse,'fine':fine,
                         'max_bound_delta_dn':float(diff.max()),
                         'p99_bound_delta_dn':float(np.quantile(diff,.99))})
    save_csv(root/'synthetic'/'tables'/'sampling_convergence.csv',rows)
    locked_coverage = []
    mesh = initial_mesh()
    for case in (item for item in cases() if item.split=='locked' and item.domain=='sampled'):
        ref,good,_,_ = render(case)
        model = reference_maps({'median':ref,'sigma':np.full_like(ref,.67),
                               'quantile_low':ref-2,'quantile_high':ref+2},Settings())
        regions = region_masks(ref)
        common = np.zeros(ref.shape,bool)
        common[6:-6,6:-6] = True
        for name,spec in mesh.items():
            bounds = get_bounds(model,spec)
            for result in region_metrics(good,bounds,model,regions,common):
                locked_coverage.append({'experiment':name,'image':case.id,
                                        'pattern':case.pattern,'shift_px':case.displacement,
                                        'shift_direction_deg':case.direction, **result})
    save_csv(root/'synthetic'/'tables'/'envelope_locked.csv',locked_coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    root = parser.parse_args().output
    real = load_csv(root/'real'/'tables'/'per_image_metrics.csv')
    synth = load_csv(root/'synthetic'/'tables'/'defect_matching.csv')
    source = Path(read_json(root/'config'/'frozen_v2.json')['source'])
    thresholds = read_json(root/'config'/'thresholds_locked.json')
    ids = {r['id'] for r in load_csv(root/'config'/'experiment_manifest.csv')}
    if len(real)!=len(ids)*5*2 or len(synth)!=len(ids)*72*2:
        raise ValueError('Incomplete matrix')
    if {r['split'] for r in real}!={'development_regression'} or any(
            r['recall_all'] or r['recall_1_2px'] or r['fp_per_die'] for r in real):
        raise ValueError('Invalid real results for unlabeled data')
    if {r['split'] for r in synth}!={'locked'}:
        raise ValueError('Synthetic validation data leaked into locked results')
    groups = {}
    for row in load_csv(root/'synthetic'/'tables'/'input_manifest.csv'):
        groups.setdefault((row['split'],int(row['id'].split('_')[1])//2),[]).append(row)
    for pair in groups.values():
        a,b = [read_tiff(root/'synthetic'/'inputs'/r['id']/'Good.tif') for r in pair]
        if len(pair)!=2 or not np.array_equal(a,b):
            raise ValueError('Optical and sampled injection backgrounds differ')
    for path,checksum in read_json(root/'verification'/'v2_equivalence_source.json').items():
        if digest(Path(path))!=checksum:
            raise ValueError('V2 source asset has changed')
    check_bounds(root)
    regions = region_masks(read_tiff(root/'models'/'reference'/'Reference.tif'))
    candidate_regions = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = pool.map(lambda r:check_real(root,r,thresholds,source,regions),real)
        for index,result in enumerate(checks,1):
            candidate_regions.extend(result)
            if index%25==0:
                print(f'Checked {index}/{len(real)} real output sets',flush=True)
    save_csv(root/'real'/'tables'/'region_candidate_metrics.csv',candidate_regions)
    tiffs = Counter(validate_map(path) for path in root.rglob('*.tif'))
    tests = subprocess.run([sys.executable,'-m','unittest','discover','-v'],
                           text=True,capture_output=True)
    (root/'verification'/'unit_test_report.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    if tests.returncode:
        raise RuntimeError('Unit test run failed')
    diagnostics(root)
    audit = {'real_experiments':len(ids),'real_output_sets':len(real),
             'synthetic_locked_rows':len(synth),'paired_background_controls':len(groups),
             'tiff_modes':dict(tiffs),'lzw_tiff_count':sum(tiffs.values()),
             'v2_pixel_identical_maps':sum(int(r['maps']) for r in load_csv(root/'verification'/'v2_equivalence.csv')),
             'v2_untouched':True,'all_unit_tests_passed':True}
    save_json(root/'verification'/'environment.json',{'platform':platform.platform(),'processor':platform.processor(),
              'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,
              'opencv_runner_threads':2,'real_image_shape':[4096,4096],
              'compute_convolutions':'float64 moments, float32 exports',
              'cache_note':'V2 photometry cached; V3 bounds loaded per change of geometry'})
    save_json(root/'verification'/'output_validation.json',audit)
    write_report(root)
    print(audit,flush=True)


if __name__=='__main__':
    main()
