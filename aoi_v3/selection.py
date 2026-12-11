"""Validation-only P0 sweeps, threshold locking, and experiment selection."""

from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from aoi_experiment.core import reference_maps, robust_global
from aoi_experiment.local import local_photometry, significant
from aoi_experiment.results import AssetStore, save_csv, save_json
from aoi_experiment.run import intensity_8bit, read_image
from .detector import Experiment, background, contrasts, region_masks, texture_for
from .geometry import envelope
from .naming import (BASELINE, BILINEAR, ELLIPSE, ELLIPSE_1PX, GAUSSIAN_TEXTURE, GRADIENT,
                     NO_EXPANSION, RECTANGLE, RECTANGLE_1PX, V2_TEXTURE, envelope_name,
                     gradient_name, sampling_name)
from .synthetic import cases, render


def initial_mesh():
    mesh = {BASELINE:dict(mode=NO_EXPANSION), RECTANGLE_1PX:dict(mode=RECTANGLE,rho=1),
            ELLIPSE_1PX:dict(mode=ELLIPSE,rho=1)}
    for mode in (BILINEAR,GRADIENT):
        mesh.update({envelope_name(mode,radius):dict(mode=mode,rho=radius)
                     for radius in (.2,.4,.6,.8,1.)})
    return mesh


def extra_mesh(bilinear_radius, gradient_radius):
    mesh = {sampling_name(bilinear_radius,angles,len(radii)):
            dict(mode=BILINEAR,rho=bilinear_radius,angles=angles,radii=radii)
            for angles,radii in product((8,16,32,64),((1.,),(.5,1.)))}
    mesh.update({gradient_name(gradient_radius,source,sigma):
                 dict(mode=GRADIENT,rho=gradient_radius,source=source,
                                             smooth_sigma=sigma)
                 for source,sigma in product(('bounds','reference'),(0.,.6,.8))})
    return mesh


def synthetic_data(output, settings):
    store = AssetStore()
    examples = []
    for case in cases():
        ref, good, defect, truth = render(case)
        # Controlled synthetic training interval, fixed before any sweep.
        stats = {'median': ref, 'sigma': np.full_like(ref, .67),
                 'quantile_low': ref-2, 'quantile_high': ref+2}
        model = reference_maps(stats, settings)
        folder = output/'synthetic'/'inputs'/case.id
        store.maps(folder, {'Reference':ref, 'Good':good, 'Defect':defect,
                            'Truth_Defects':truth.astype(np.uint8)*255})
        examples.append((case, model, good, defect, truth))
    save_csv(output/'synthetic'/'tables'/'input_manifest.csv',[asdict(row[0]) for row in examples])
    return examples


def get_bounds(model, spec):
    return envelope(model['Reference'], model['Reference_Minimum'],
                    model['Reference_Maximum'], model['Reference_Zone'] != 0, **spec)


def region_metrics(inspection, bounds, model, regions, common=None):
    care = model['Reference_Zone'] != 0
    miss = np.maximum(inspection-bounds.high,0)+np.maximum(bounds.low-inspection,0)
    delta = (bounds.high-bounds.low)-model['W_Reference']
    common = bounds.valid if common is None else common
    for name, region in regions.items():
        mask = care & region
        matched = mask & common
        n, m = int(mask.sum()), int(matched.sum())
        values, widths = miss[matched], delta[matched]
        yield {'region': name, 'region_pixels': n, 'common_pixels': m,
               'coverage': float(np.mean(values == 0)) if m else '',
               'actual_coverage': float(np.mean(miss[mask] == 0)) if n else '',
               'valid_fraction': float(np.count_nonzero(bounds.valid & mask)/n) if n else '',
               'miss_p99': float(np.quantile(values,.99)) if m else '',
               'miss_max': float(values.max()) if m else '',
               'delta_width_mean': float(np.mean(widths)) if m else '',
               'delta_width_median': float(np.median(widths)) if m else '',
               'delta_width_p95': float(np.quantile(widths,.95)) if m else '',
               'delta_width_p99': float(np.quantile(widths,.99)) if m else ''}


def validation_tiles(split, model, settings):
    ref = model['Reference']
    masks = region_masks(ref)
    # Choose locations from Golden alone using a fixed grid with a 16 px context.
    positions = [(y,x) for y in range(64, ref.shape[0]-228, 192)
                 for x in range(64, ref.shape[1]-228, 192)]
    named = []
    for name in ('edge_proxy','corner_proxy','flat_proxy'):
        y,x = max(positions, key=lambda t: np.count_nonzero(
            masks[name][t[0]:t[0]+192,t[1]:t[1]+192]))
        named.append((name,y,x))
    tiles = []
    for row in split:
        if row['role'] != 'validation':
            continue
        path = Path(row['path'])
        inspection, _, _ = robust_global(intensity_8bit(read_image(path)), ref)
        _, _, _, residual = local_photometry(inspection, ref, settings)
        for name,y,x in named:
            s = np.s_[y:y+192,x:x+192]
            tile_model = {k:v[s].copy() for k,v in model.items()}
            meta = {'image':path.name,'region_selected':name,'x':x,'y':y,
                    'width':192,'height':192,'validation_context':16}
            tiles.append((meta,tile_model,inspection[s].copy(),residual[s].copy()))
    return tiles


def geometry_scan(examples, tiles, mesh):
    rows = []
    for case, model, good, _, _ in examples:
        if case.split != 'validation':
            continue
        regions = region_masks(model['Reference'])
        interior = np.zeros(good.shape,bool)
        interior[6:-6,6:-6] = True
        for name, spec in mesh.items():
            bounds = get_bounds(model,spec)
            for row in region_metrics(good,bounds,model,regions,interior):
                rows.append({'domain':'synthetic_validation','image':case.id,
                             'pattern':case.pattern,'shift_px':case.displacement,
                             'experiment':name, **row})
    for meta, model, good, _ in tiles:
        regions = region_masks(model['Reference'])
        interior = np.zeros(good.shape,bool)
        interior[16:-16,16:-16] = True
        for name, spec in mesh.items():
            bounds = get_bounds(model,spec)
            for row in region_metrics(good,bounds,model,regions,interior):
                rows.append({'domain':'real_validation_roi','image':meta['image'],
                             'pattern':meta['region_selected'],'shift_px':'',
                             'experiment':name,**row})
    return rows


def select_geometry(rows, mesh, mode):
    # Engineering coverage proxy: recover 90% of the 1 px ellipse's small-shift
    # edge coverage gain, then prefer the smallest tested physical radius.
    subset = [r for r in rows if r['domain']=='synthetic_validation'
              and .0 < r['shift_px'] <= .4 and r['region']=='edge_proxy' and r['common_pixels']]
    groups = {}
    for row in subset:
        groups.setdefault(row['experiment'], []).append(row)
    scores = {key: sum(r['coverage']*r['common_pixels'] for r in vals)/
              sum(r['common_pixels'] for r in vals) for key, vals in groups.items()}
    target = scores[BASELINE]+.9*max(0,scores[ELLIPSE_1PX]-scores[BASELINE])
    options = sorted((key for key in groups if mesh[key]['mode']==mode),
                     key=lambda key:mesh[key]['rho'])
    passing = [key for key in options if scores[key] >= target]
    winner = passing[0] if passing else max(options, key=lambda key:scores[key])
    return winner, {'coverage_proxy_target':target,'achieved':scores[winner],
                    'selection_passed_proxy':bool(passing),'coverage_by_radius':{
                        key:scores[key] for key in (BASELINE,ELLIPSE_1PX,*options)}}


def sample_centers(shape, margin=16, stride=3):
    grid = np.meshgrid(np.arange(margin,shape[0]-margin,stride),
                       np.arange(margin,shape[1]-margin,stride), indexing='ij')
    return tuple(axis.ravel() for axis in grid)


def fixed_calibration_scales(model, sigmas=(1.5, 2.0)):
    """Freeze the full-Golden texture scales and midpoints before ROI calibration."""
    scales = {key:texture_for(model,key)[0] for key in sigmas}
    scales[V2_TEXTURE] = model['Texture_Scale']
    return {key:(scale,float(np.median(scale))) for key,scale in scales.items()}


def calibrate_variant(tiles, specs, settings, variant, frozen, fixed_scales):
    accumulated = []
    key = variant.texture_sigma if variant.fixed == GAUSSIAN_TEXTURE else V2_TEXTURE
    full_scale, midpoint = fixed_scales[key]
    for meta, model, img, residual in tiles:
        bounds = get_bounds(model, specs[variant.geometry])
        x,y = meta['x'],meta['y']
        tile_scale = full_scale[y:y+img.shape[0],x:x+img.shape[1]]
        texture = tile_scale if variant.fixed==GAUSSIAN_TEXTURE else None
        f, ca = contrasts(img,residual,model,settings,bounds,variant,texture)
        sel = sample_centers(img.shape)
        # Match the full-image detector's Fixed scale, including its global midpoint.
        weight = np.clip((midpoint + 1)/(tile_scale[sel] + 1),.5,2.)**settings.texture_gamma
        fixed_score = np.abs(f['Fixed_Contrast'][sel])*weight
        bg = background(ca, model['Reference_Zone'] != 0,settings,variant,sel)
        _, z = significant(ca,bg,frozen['floor'])
        accumulated.append([fixed_score.ravel(),np.abs(ca[sel]).ravel(),
                            np.abs(z[sel]).ravel(),bg['Background_Valid'][sel].ravel()])
    f, ca, z, supported = map(np.concatenate,zip(*accumulated))
    target = frozen['background_target_fraction_per_branch']
    quantile = 1-target
    eligible = np.where((z>frozen['z']) & supported,ca,0)
    thresholds = {'fixed':float(np.quantile(f,quantile)),
                  'contrast':float(np.quantile(eligible,quantile)),
                  'z':frozen['z'],'floor':frozen['floor']}
    rates = {'validation_pixels':len(f),'target_branch_exceedance':target,
             'fixed_full_reference_midpoint':midpoint}
    for name, t in (('frozen',frozen),('recalibrated',thresholds)):
        fm = f>t['fixed']
        am = supported & (ca>t['contrast']) & (z>t['z'])
        rates.update({f'{name}_fixed_rate':float(fm.mean()),f'{name}_adaptive_rate':float(am.mean()),
                      f'{name}_union_rate':float((fm|am).mean())})
    return thresholds,rates


def build_geometry(output, model, specs, variants):
    times, files = {}, {}
    store = AssetStore()
    low, high = model['Reference_Minimum'],model['Reference_Maximum']
    for key in dict.fromkeys(v.geometry for v in variants):
        start = perf_counter()
        bounds = get_bounds(model,specs[key])
        times[key] = (perf_counter()-start)*1000
        folder = output/'models'/'envelope'/key
        store.maps(folder,{'L':low,'U':high,'Lg':bounds.low,'Ug':bounds.high,
                           'Delta_Neg':low-bounds.low,'Delta_Pos':bounds.high-high,
                           'Wstat':model['W_Reference'],'Wgeo':(low-bounds.low)+(bounds.high-high),
                           'Support':bounds.support,'Valid':bounds.valid.astype(np.uint8)*255})
        files[key]=folder
        print(f'{key}: full-size model built in {times[key]:.0f} ms',flush=True)
    save_json(output/'config'/'model_manifest.json',{key:{'parameters':specs[key],
              'path':folder.relative_to(output).as_posix(),'offline_ms':times[key]}
              for key,folder in files.items()})
    return times
