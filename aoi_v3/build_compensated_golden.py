"""Train a photometrically compensated Golden and export four geometric envelopes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from aoi_experiment.core import reference_maps, stack_statistics
from aoi_experiment.local import local_photometry
from aoi_experiment.results import AssetStore, read_tiff, save_csv, save_json
from aoi_experiment.run import intensity_8bit, load_model, read_image
from aoi_experiment.verify import rows_in
from .baseline import digest, frozen_v2
from .geometry import envelope
from .naming import BILINEAR, GRADIENT, HESSIAN, TENSOR


ALGORITHMS = {'m1':BILINEAR, 'm2':TENSOR, 'm3':GRADIENT, 'm3h':HESSIAN}


def normalize_train_image(path, gain, offset, reference, settings):
    raw = intensity_8bit(read_image(path)).astype(np.float32,copy=False)
    globally_aligned = raw*gain+offset
    _,_,local_bias,_ = local_photometry(globally_aligned,reference,settings)
    return globally_aligned-local_bias


def train_model(v2, output, workers, window):
    settings,_,split = frozen_v2(v2)
    training = rows_in(v2/'model_photometry.csv')
    training_paths = [row['path'] for row in training]
    if len(training_paths)!=len(set(training_paths)) or set(training_paths)!={
            row['path'] for row in split if row['role']=='model'}:
        raise ValueError('Stored global calibration does not cover the exact model split')
    settings = replace(settings,center='median',envelope='quantile',morph_radius=0,
                       local='offset',local_window=window)
    v2_folder = v2/'baseline'/'reference'
    preliminary = read_tiff(v2_folder/'Reference.tif')
    old_care = read_tiff(v2_folder/'Reference_Zone.tif')
    if not np.all(old_care):
        raise ValueError('The frozen V2 local offset path requires the full-frame Care Area')
    start = perf_counter()
    with TemporaryDirectory(prefix='.training_stack_',dir=output) as temp:
        stack = np.lib.format.open_memmap(Path(temp)/'normalized.npy',mode='w+',dtype=np.float32,
                                        shape=(len(training),*preliminary.shape))
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for index in range(0,len(training),workers):
                    chunk = training[index:index+workers]
                    tasks = [pool.submit(normalize_train_image,Path(row['path']),float(row['gain']),
                                         float(row['offset_dn8']),preliminary,settings) for row in chunk]
                    for pos,task in enumerate(tasks):
                        stack[index+pos] = task.result()
                    if index+len(chunk)==len(training) or (index+len(chunk))%6==0:
                        print(f'Photometry: {index+len(chunk)}/{len(training)} training images',flush=True)
            stats = stack_statistics(stack,[(1.,0.)]*len(training),include_mean=False)
        finally:
            stack._mmap.close()
    model = reference_maps(stats,settings)
    assets = output/'models'/'training_reference'
    AssetStore().maps(assets,model)
    save_csv(output/'config'/'model_photometry.csv',training)
    save_csv(output/'config'/'split_manifest.csv',split)
    save_json(output/'config'/'training_model.json',{
        'training_images':len(training),'source':str(v2.resolve()),'local_offset_window_px':window,
        'global_photometry':'Reuse V2 frozen gain and offset per training image',
        'local_photometry':'Fit one local offset field per training image against the frozen V2 Golden',
        'rebuild_passes':1,'center':'pixel-wise median','statistical_bounds':'P05 / P95',
        'sigma':'1.4826 × pixel-wise MAD across training images',
        'frozen_input_hashes':{str(p):digest(p) for p in (
            v2/'model_photometry.csv',v2/'split_manifest.csv',v2_folder/'Reference.tif')},
        'train_and_export_seconds':perf_counter()-start})
    print('Compensated training Golden written',flush=True)


def check_bounds(bounds, low, golden, high, method):
    if not all(np.isfinite(value).all() for value in (bounds.low,bounds.high,bounds.support)):
        raise ValueError(f'{method}: nonfinite envelope')
    if not (np.all(bounds.low<=low) and np.all(low<=golden)
            and np.all(golden<=high) and np.all(high<=bounds.high)):
        raise ValueError(f'{method}: envelope containment failed')
    if (not np.array_equal(bounds.low[~bounds.valid],low[~bounds.valid]) or
            not np.array_equal(bounds.high[~bounds.valid],high[~bounds.valid])):
        raise ValueError(f'{method}: missing fallback to statistical bounds')


def build_envelopes(output, radii):
    source = output/'models'/'training_reference'
    model = load_model(source)
    golden,low,high = (model[name] for name in ('Reference','Reference_Minimum','Reference_Maximum'))
    care = model['Reference_Zone']!=0
    store = AssetStore()
    jobs = []
    for alias,mode in ALGORITHMS.items():
        radius = radii[alias]
        folder = output/'models'/'envelopes'/f'{mode}_radius_{radius:g}px'.replace('.','p')
        if folder.exists():
            raise FileExistsError(folder)
        jobs.append((alias,mode,radius,folder))
    rows = []
    for alias,mode,radius,folder in jobs:
        print(f'{alias.upper()}: building radius {radius:g} px',flush=True)
        start = perf_counter()
        bounds = envelope(golden,low,high,care,mode,radius)
        elapsed = perf_counter()-start
        check_bounds(bounds,low,golden,high,alias)
        down,up = low-bounds.low,bounds.high-high
        added = down+up
        store.maps(folder,{'Reference_Minimum':bounds.low,'Reference_Maximum':bounds.high,
                           'Reference_Envelope_Width':bounds.high-bounds.low,
                           'Geometric_Lower_Expansion':down,'Geometric_Upper_Expansion':up,
                           'Geometric_Envelope_Width':added,'Geometry_Support':bounds.support,
                           'Geometry_Valid':bounds.valid.astype(np.uint8)*255,**bounds.diagnostics})
        for filename in ('Reference','Sigma_Reference','Texture_Scale','Reference_Zone',
                         'Gradient_Magnitude','Gradient_Orientation'):
            (folder/f'{filename}.tif').hardlink_to(source/f'{filename}.tif')
        for filename,original in (('Statistical_Reference_Minimum','Reference_Minimum'),
                                  ('Statistical_Reference_Maximum','Reference_Maximum'),
                                  ('Statistical_Envelope_Width','W_Reference')):
            (folder/f'{filename}.tif').hardlink_to(source/f'{original}.tif')
        values = added[bounds.valid]
        if not values.size:
            raise ValueError(f'{alias}: radius {radius:g} leaves no valid envelope')
        q50,q95,q99 = np.quantile(values,[.5,.95,.99])
        row = {'algorithm':alias.upper(),'mode':mode,'radius_px':radius,
               'valid_fraction':float(bounds.valid.sum()/care.sum()),
               'extra_width_median_dn':float(q50),'extra_width_p95_dn':float(q95),
               'extra_width_p99_dn':float(q99),'extra_width_max_dn':float(values.max()),
               'envelope_compute_s':elapsed,'folder':folder.relative_to(output).as_posix()}
        rows.append(row)
        save_json(folder/'algorithm.json',{
            **row,'direction_count':16 if mode in (BILINEAR,TENSOR) else None,
            'ring_scales':[.5,1.] if mode in (BILINEAR,TENSOR) else None,
            'tensor_eta':.3 if mode==TENSOR else None,
            'gradient_source':'envelope_bounds' if mode in (GRADIENT,HESSIAN) else None})
        del bounds,values,down,up,added
    return rows


def verify_tiffs(output):
    count = 0
    for path in output.rglob('*.tif'):
        is_mask = path.stem in ('Geometry_Valid','Reference_Zone')
        with Image.open(path) as image:
            valid_mode = image.mode==('L' if is_mask else 'F')
            if image.tag_v2.get(259)!=5 or not valid_mode or (
                    not is_mask and image.tag_v2.get(339)!=(3,)):
                raise ValueError(f'Invalid TIFF type or compression: {path}')
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2',type=Path,default=Path('AOI_V2_Strict_20261210'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--radius',type=float,required=True,help='Radius in pixels for all four models')
    for alias in ALGORITHMS:
        parser.add_argument(f'--{alias}-radius',type=float,help='Override the common radius in pixels')
    parser.add_argument('--local-window',type=int,default=41)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--envelopes-only',action='store_true',help='Reuse the Golden saved in this output')
    args = parser.parse_args()
    radii = {alias:(getattr(args,f'{alias}_radius') if getattr(args,f'{alias}_radius') is not None
                    else args.radius) for alias in ALGORITHMS}
    if any(not math.isfinite(r) or r<0 for r in radii.values()):
        parser.error('Radii must be nonnegative and finite')
    if args.local_window<1 or args.local_window%2==0 or args.workers<1:
        parser.error('Use a positive odd local window and at least one worker')
    cv2.setNumThreads(1)
    output = args.output.resolve()
    if not args.envelopes_only:
        output.mkdir(parents=True,exist_ok=False)
        train_model(args.v2.resolve(),output,args.workers,args.local_window)
    rows = build_envelopes(output,radii)
    table = output/'tables'/'envelope_comparison.csv'
    save_csv(table,(rows_in(table) if table.exists() else [])+rows)
    audit = {'verified_lzw_tiffs':verify_tiffs(output),'new_envelopes':len(rows),
             'containment_and_fallback_checked':True,'radii_px':radii}
    save_json(output/'verification'/'output_validation.json',audit)
    print(audit,flush=True)


if __name__ == '__main__':
    main()
