"""Export the exact references used by each full-die and ROI experiment."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from aoi_experiment.core import Settings, fixed_maps
from aoi_experiment.results import AssetStore, read_tiff, save_csv, save_json
from aoi_experiment.run import load_model
from aoi_experiment.verify import rows_in
from .baseline import read_json
from .geometry import adaptive_normalization
from .selection import extra_mesh, get_bounds, initial_mesh


def normalization_for(low, high, geo_low, geo_high, ratio):
    if ratio == 1:
        # The frozen V2 path subtracts the two expanded bounds directly.
        width = np.clip(geo_high-geo_low, 0, 120)
        return width, 1.5+.08*width
    return adaptive_normalization(high-low, (low-geo_low)+(geo_high-high), ratio)


def compensated_reference(reference, gain, offset):
    return gain*reference+offset


def link_maps(folder, sources):
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        os.link(path, folder/f'{name}.tif')


COMMON = ('Reference', 'Sigma_Reference', 'Reference_Zone',
          'Gradient_Magnitude', 'Gradient_Orientation')

SOURCE_REFERENCE = {
    'Statistical_Reference_Minimum': 'Reference_Minimum',
    'Statistical_Reference_Maximum': 'Reference_Maximum',
    'Statistical_Envelope_Width': 'W_Reference',
}

BOUNDS_REFERENCE = {
    'Reference_Minimum': 'Lg', 'Reference_Maximum': 'Ug',
    'Geometric_Envelope_Width': 'Wgeo',
    'Geometric_Lower_Expansion': 'Delta_Neg', 'Geometric_Upper_Expansion': 'Delta_Pos',
    'Geometry_Valid': 'Valid', 'Geometry_Support': 'Support',
}

V2_PHOTOMETRY = ('Inspection', 'Local_Gain_Map', 'Local_Offset_Map',
                 'Residual_After_Local_Correction')


def full_reference(folder, output, spec, sample_image):
    reference = output/'models'/'reference'
    bounds = output/'models'/'envelope'/spec['geometry']
    stats = output/'real'/'statistics'/spec['id']/sample_image
    sources = {name:reference/f'{name}.tif' for name in COMMON}
    sources.update({name:reference/f'{src}.tif' for name,src in SOURCE_REFERENCE.items()})
    sources.update({name:bounds/f'{src}.tif' for name,src in BOUNDS_REFERENCE.items()})
    sources.update(Texture_Scale=stats/'Fixed_Texture_Scale.tif',
                   Fixed_Sensitivity=stats/'Fixed_Sensitivity.tif')
    link_maps(folder,sources)


def export_full(output, staging, storage, specs, tests, labels, settings, floor):
    store = AssetStore()
    reference = read_tiff(output/'models'/'reference'/'Reference.tif')
    low = read_tiff(output/'models'/'reference'/'Reference_Minimum.tif')
    high = read_tiff(output/'models'/'reference'/'Reference_Maximum.tif')
    care = read_tiff(output/'models'/'reference'/'Reference_Zone.tif') != 0
    if settings.width != 'symmetric':
        raise ValueError('This V3 export expects the validated symmetric V2 width')
    rows = []
    for spec in specs:
        name, geometry, ratio = spec['id'], spec['geometry'], float(spec['ratio'])
        folder = staging/'references'/name
        full_reference(folder,output,spec,tests[0])
        bounds = output/'models'/'envelope'/geometry
        down, up = read_tiff(bounds/'Lg.tif'),read_tiff(bounds/'Ug.tif')
        width, denom = normalization_for(low,high,down,up,ratio)
        store.maps(folder,{'Reference_Envelope_Width':up-down,
                           'Adaptive_Normalization_Width':width,
                           'Adaptive_Normalization_Denominator':denom})
        save_json(folder/'reference_metadata.json',{
            'experiment_id':name,'experiment_name_zh':labels[name],
            'reference_scope':'full_die_training_assets','settings':spec,
            'images':tests,'geometry_id':spec['geometry'],
            'adaptive_width_limit_dn':120, 'adaptive_noise_floor':floor,
            'compensated_reference_formula':'V2 local gain * Golden + V2 local offset',
            'adaptive_background_scope':'candidate_evaluation_centers; outside is NaN',
        })
        rows.append({'experiment_id':name,'experiment_name_zh':labels[name],
                     'scope':'full_die','roi':'','location':f'references/{name}',
                     'linked_images':len(tests)})
    for image in tests:
        source = output/'real'/'v2_frozen'/'images'/image
        gain = read_tiff(source/'Local_Gain_Map.tif')
        offset = read_tiff(source/'Local_Offset_Map.tif')
        inspection = read_tiff(source/'Inspection.tif')
        residual = read_tiff(source/'Residual_After_Local_Correction.tif')
        corrected = compensated_reference(reference,gain,offset)
        if not np.array_equal(inspection-corrected,residual,equal_nan=True):
            raise ValueError(f'V2 compensated reference does not reproduce its residual: {image}')
        shared = storage/image
        store.save(shared/'Compensated_Reference.tif',corrected)
        for spec in specs:
            name = spec['id']
            folder = staging/'references'/name
            stats = output/'real'/'statistics'/name/image
            for alias, actual in (('Texture_Scale','Fixed_Texture_Scale'),
                                  ('Fixed_Sensitivity','Fixed_Sensitivity')):
                common = folder/f'{alias}.tif'
                individual = stats/f'{actual}.tif'
                if not os.path.samefile(common,individual) and not np.array_equal(
                        read_tiff(common),read_tiff(individual),equal_nan=True):
                    raise ValueError(f'Unexpected image-dependent {alias}: {name}/{image}')
            work = folder/'per_image'/image
            link_maps(work,{**{key:source/f'{key}.tif' for key in V2_PHOTOMETRY},
                            'Compensated_Reference':shared/'Compensated_Reference.tif',
                            'Adaptive_Contrast_Scale':stats/'Adaptive_Contrast_Scale.tif',
                            'Adaptive_Sensitivity_Scale':stats/'Adaptive_Sensitivity_Scale.tif',
                            'Adaptive_Background_Sigma':stats/'Background_Raw_Scale.tif',
                            'Adaptive_Evaluated':stats/'Adaptive_Evaluated.tif'})
            denominator = read_tiff(folder/'Adaptive_Normalization_Denominator.tif')
            saved_contrast = read_tiff(work/'Adaptive_Contrast_Scale.tif')
            expected = np.where(care,residual/denominator,np.nan)
            if not np.array_equal(expected,saved_contrast,equal_nan=True):
                raise ValueError(f'Normalization denominator does not reproduce Ca: {name}/{image}')
            raw = read_tiff(work/'Adaptive_Background_Sigma.tif')
            support = read_tiff(stats/'Background_Support.tif')
            effective = np.maximum(raw,np.where(support<6,np.float32(2*floor),np.float32(floor)))
            store.save(work/'Adaptive_Background_Sigma_Effective.tif',effective)
        print(f'{image}: exported and verified {len(specs)} reference sets',flush=True)
    return rows


def export_roi(output,staging,labels):
    enrolled = set(row['experiment'] for row in rows_in(output/'real'/'tables'/'envelope_validation_rois.csv'))
    selection = read_json(output/'config'/'selection.json')
    full_mesh = initial_mesh()
    bilinear = full_mesh[selection['bilinear_envelope']]['rho']
    gradient = full_mesh[selection['gradient_envelope']]['rho']
    mesh = {**full_mesh,**extra_mesh(bilinear,gradient)}
    if set(mesh) != enrolled:
        raise ValueError('ROI reference sweep differs from the recorded experiment matrix')
    model = load_model(output/'models'/'reference')
    rois = {row['region_selected']:row for row in rows_in(output/'real'/'tables'/'validation_rois.csv')}
    store = AssetStore()
    rows = []
    for roi, coords in rois.items():
        x,y,w,h = (int(coords[k]) for k in ('x','y','width','height'))
        view = {k:v[y:y+h,x:x+w] for k,v in model.items()}
        low,high = view['Reference_Minimum'],view['Reference_Maximum']
        for name,spec in mesh.items():
            effective = get_bounds(view,spec)
            width,denom = normalization_for(low,high,effective.low,effective.high,1.)
            folder = staging/'validation_reference_rois'/name/roi
            store.maps(folder,{
                **{key:view[key] for key in COMMON}, 'Texture_Scale':view['Texture_Scale'],
                'Statistical_Reference_Minimum':low,'Statistical_Reference_Maximum':high,
                'Reference_Minimum':effective.low,'Reference_Maximum':effective.high,
                'Statistical_Envelope_Width':high-low,
                'Reference_Envelope_Width':effective.high-effective.low,
                'Geometric_Envelope_Width':(low-effective.low)+(effective.high-high),
                'Geometry_Valid':effective.valid.astype(np.uint8)*255,
                'Geometry_Support':effective.support,
                'Adaptive_Normalization_Width':width,
                'Adaptive_Normalization_Denominator':denom,
            })
            save_json(folder/'reference_metadata.json',{'experiment_id':name,'settings':spec,
                'roi':roi,'x':x,'y':y,'width':w,'height':h,
                'validation_context_px':int(coords['validation_context']),
                'reference_scope':'validation_roi_training_assets'})
            rows.append({'experiment_id':name,'experiment_name_zh':labels[name],
                         'scope':'validation_roi','roi':roi,
                         'location':f'validation_reference_rois/{name}/{roi}',
                         'linked_images':0})
    return rows


def export_reference_assets(output):
    output = Path(output)
    real = output/'real'
    if any(path.exists() for path in (real/'references',real/'validation_reference_rois',
                                      real/'tables'/'reference_assets.csv')):
        raise FileExistsError(f'Reference export already exists in {real}')
    specs = rows_in(output/'config'/'experiment_manifest.csv')
    labels = {row['experiment_id']:row['experiment_name_zh']
              for row in rows_in(output/'tables'/'experiment_names.csv')}
    tests = [Path(row['path']).stem for row in rows_in(output/'config'/'split_manifest.csv')
             if row['role']=='test']
    frozen = read_json(output/'config'/'frozen_v2.json')
    settings = Settings(**frozen['config'])
    floor = frozen['thresholds']['floor']
    recalibrated = read_json(output/'config'/'thresholds_locked.json')['recalibrated']
    if any(row['floor']!=floor for row in recalibrated.values()):
        raise ValueError('Multiple noise floors require separate effective sigma exports')
    with TemporaryDirectory(prefix='.reference_export_',dir=real) as temp:
        staging = Path(temp)
        rows = export_full(output,staging,staging/'shared',specs,tests,labels,settings,floor)
        rows += export_roi(output,staging,labels)
        save_csv(staging/'reference_assets.csv',rows)
        count = 0
        for name in ('references','validation_reference_rois'):
            for path in (staging/name).rglob('*.tif'):
                with Image.open(path) as image:
                    mask = path.stem in ('Reference_Zone','Geometry_Valid','Adaptive_Evaluated')
                    if (image.tag_v2.get(259)!=5 or image.mode!=('L' if mask else 'F') or
                            (not mask and image.tag_v2.get(339)!=(3,))):
                        raise ValueError(f'Unexpected TIFF encoding or pixel type: {path}')
                count += 1
        for name in ('references','validation_reference_rois'):
            (staging/name).rename(real/name)
        (real/'tables').mkdir(exist_ok=True)
        (staging/'reference_assets.csv').rename(real/'tables'/'reference_assets.csv')
    result = {'full_die_experiments':len(specs),'tested_images':len(tests),
              'full_die_compensation_sets_verified':len(specs)*len(tests),
              'validation_roi_variants':len({row['experiment_id'] for row in rows
                                             if row['scope']=='validation_roi'}),
              'validation_roi_reference_sets':len(rows)-len(specs),
              'verified_lzw_tiffs':count}
    save_json(output/'verification'/'reference_export_validation.json',result)
    print(result,flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    export_reference_assets(parser.parse_args().output)
