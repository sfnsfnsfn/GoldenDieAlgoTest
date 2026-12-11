"""Execute V3 P0 geometry, statistics, decoupling and frozen comparisons."""

import argparse
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

import cv2
import numpy as np

from aoi_experiment.core import robust_global
from aoi_experiment.local import local_photometry, significant
from aoi_experiment.results import AssetStore, CANDIDATE_COLUMNS, read_tiff, save_csv, save_json
from aoi_experiment.run import link_tiffs, load_model
from .baseline import digest, frozen_v2, read_json
from .detector import Experiment, background, contrasts, detect, gates, region_masks, texture_for
from .geometry import Bounds
from .naming import (BASELINE, BILINEAR, COMBINATIONS, ELLIPSE_1PX, GAUSSIAN_TEXTURE, GRADIENT,
                     HARD_RING, RECTANGLE_1PX, SOFT_RING, SOFT_RING_EXPERIMENT, hard_ring_name,
                     texture_name, width_weight_name, write_catalog)
from .selection import (build_geometry, calibrate_variant, extra_mesh, fixed_calibration_scales,
                        geometry_scan, get_bounds, initial_mesh, region_metrics, select_geometry,
                        synthetic_data, validation_tiles)


def load_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def component_match(mask, truth):
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    overlapping = np.unique(labels[truth & mask])
    hit = bool(overlapping.size)
    return hit, count-1-int(hit)


def synthetic_stats(example, variant, settings, bounds, thresholds, frozen, texture, store, folder):
    case, model, good, defect, truth = example
    scope = np.zeros(good.shape,bool)
    scope[13:-13,13:-13] = True
    responses = []
    for image in (good,defect):
        inspection = (robust_global(image,model['Reference'])[0]
                      if case.domain=='optical' else image)
        _, _, _, residual = local_photometry(inspection,model['Reference'],settings)
        f, ca = contrasts(inspection,residual,model,settings,bounds,variant,texture)
        bg = background(ca, model['Reference_Zone'] != 0, settings, variant, np.nonzero(scope))
        _, z = significant(ca,bg,frozen['floor'])
        responses.append((f,ca,z,bg,residual))
    f0,c0,z0,_,res0 = responses[0]
    f1,c1,z1,bg1,res1 = responses[1]
    input_peak = float(np.max(np.abs(defect-good)[truth]))
    delta_f = (f1['Fixed_Contrast']-f0['Fixed_Contrast'])[truth]
    delta_r = (res1-res0)[truth]
    f_response = float(np.max(np.abs(delta_f)))
    z_response = (z1-z0)[truth]
    ca_response = (c1-c0)[truth]
    rows = []
    for regime, t in (('frozen',frozen),('recalibrated',thresholds)):
        f, a = gates(f1,c1,z1,bg1['Background_Valid'] & scope,t)
        f, a = f & scope, a & scope
        fgood, agood = gates(f0,c0,z0,responses[0][3]['Background_Valid'] & scope,t)
        found, fp = component_match(f|a,truth)
        baseline_hit = bool(np.any((fgood|agood)&truth&scope))
        new_hit = bool(np.any((f|a)&~(fgood|agood)&truth))
        rows.append({'experiment':variant.id, **asdict(case), 'threshold_mode':regime,
                     'detected':int(found),'fixed_hit':int(np.any(f&truth)),
                     'adaptive_hit':int(np.any(a&truth)),
                     'normal_overlap':int(baseline_hit),'paired_new_hit':int(new_hit),
                     'unmatched_components':fp,
                     'normal_pair_components':cv2.connectedComponents(
                        ((fgood|agood)&scope).astype(np.uint8),connectivity=8)[0]-1,
                     'input_peak_dn':input_peak,'fixed_peak_retention':f_response/input_peak,
                     'fixed_signed_peak_dn':float(np.max(case.polarity*delta_f)),
                     'local_peak_retention':float(np.max(np.abs(delta_r)))/input_peak,
                     'local_signed_peak_dn':float(np.max(case.polarity*delta_r)),
                     'adaptive_delta_ca_peak':float(np.max(np.abs(ca_response))),
                     'adaptive_delta_z_peak':float(np.max(np.abs(z_response))),
                     'adaptive_signed_ca_peak':float(np.max(case.polarity*ca_response)),
                     'adaptive_signed_z_peak':float(np.max(case.polarity*z_response)),
                     'adaptive_above_threshold_pixels':int(a.sum()),
                     'normal_region_pixels':int(scope.sum())})
        # One reproducible 1 px fixture per pattern and injection domain for inspection.
        if store is not None and case.split=='locked' and case.size==1 and case.polarity==1:
            if regime == 'frozen':
                store.maps(folder/'statistics'/variant.id/case.id,{
                    'Fixed_Contrast':f1['Fixed_Contrast'],'Fixed_Sensitivity':f1['Fixed_Sensitivity'],
                    'Adaptive_Contrast_Scale':c1,'Adaptive_Sensitivity_Scale':np.where(scope,z1,np.nan),
                    'Background_Location':bg1['Background_Location'],
                    'Background_Raw_Scale':bg1['Background_Raw_Scale'],
                    'Background_Neff':bg1['Background_Neff']})
            image = np.rint(defect).clip(0,255).astype(np.uint8)
            from aoi_experiment.results import candidate_products
            final, _, overlay = candidate_products(image,f,a,f1['Fixed_Contrast'],c1,z1,
                                                   rank_by_area=True)
            store.maps(folder/'combined'/variant.id/case.id/regime,{
                'Fixed_Defects':f.astype(np.uint8)*255,'Adaptive_Defects':a.astype(np.uint8)*255,
                'Final_Defects':final,'Defect_Overlay':overlay})
    return rows


def evaluate_synthetic(data, variants, specs, settings, locked, frozen, split, output=None):
    store = AssetStore() if output is not None else None
    rows = []
    for source in data:
        case,model,*_ = source
        if case.split != split:
            continue
        bounds, textures = {}, {}
        for variant in variants:
            if variant.geometry not in bounds:
                bounds[variant.geometry] = get_bounds(model,specs[variant.geometry])
            sigma = variant.texture_sigma
            if variant.fixed==GAUSSIAN_TEXTURE and sigma not in textures:
                textures[sigma] = texture_for(model,sigma)[0]
            rows.extend(synthetic_stats(source,variant,settings,bounds[variant.geometry],
                                        locked[variant.id],frozen,textures.get(sigma),store,output))
    return rows


def validation_preference(rows, options, control):
    scores = {}
    for key in options:
        group = [r for r in rows if r['experiment']==key and r['threshold_mode']=='recalibrated']
        micro = [r for r in group if r['size']<=2]
        scores[key] = {'micro_hits':sum(r['paired_new_hit'] for r in micro),
                       'micro_cases':len(micro),
                       'background_components':sum(r['normal_pair_components'] for r in group)}
    baseline = scores[control]
    passed = [key for key in options if scores[key]['micro_hits']>baseline['micro_hits']
              and scores[key]['background_components']<=baseline['background_components']]
    selected = max(passed,key=lambda key:(scores[key]['micro_hits'],
                   -scores[key]['background_components'])) if passed else control
    return selected,scores


def split_experiments(output, model, settings, split, frozen, data):
    tiles = validation_tiles(split,model,settings)
    save_csv(output/'real'/'tables'/'validation_rois.csv',[entry[0] for entry in tiles])
    specs = initial_mesh()
    rows = geometry_scan(data,tiles,specs)
    bilinear, bilinear_screen = select_geometry(rows,specs,BILINEAR)
    gradient, gradient_screen = select_geometry(rows,specs,GRADIENT)
    extra = extra_mesh(specs[bilinear]['rho'],specs[gradient]['rho'])
    rows.extend(geometry_scan(data,tiles,extra))
    specs.update(extra)
    save_csv(output/'synthetic'/'tables'/'envelope_validation.csv',
             [r for r in rows if r['domain']=='synthetic_validation'])
    save_csv(output/'real'/'tables'/'envelope_validation_rois.csv',
             [r for r in rows if r['domain']=='real_validation_roi'])
    print(f'Geometry sweep locked {bilinear}, {gradient}',flush=True)
    textures = [Experiment(texture_name(sigma),fixed=GAUSSIAN_TEXTURE,texture_sigma=sigma)
                for sigma in (2.,1.5)]
    statistics = [Experiment(SOFT_RING_EXPERIMENT,stat=SOFT_RING),
                  *(Experiment(hard_ring_name(inner),stat=HARD_RING,inner=inner)
                    for inner in (2.,1.5,3.))]
    variants = [Experiment(BASELINE),*(Experiment(key,geometry=key)
                for key in (RECTANGLE_1PX,ELLIPSE_1PX,bilinear,gradient)),*textures,*statistics]
    thresholds, calibration = {}, []
    fixed_scales = fixed_calibration_scales(model)

    def lock(variants):
        for variant in variants:
            thresholds[variant.id],rates = calibrate_variant(
                tiles,specs,settings,variant,frozen,fixed_scales)
            calibration.append({'experiment':variant.id, **thresholds[variant.id], **rates})
            print(f'{variant.id}: validation thresholds locked',flush=True)

    lock(variants)
    val = evaluate_synthetic(data,variants,specs,settings,thresholds,frozen,'validation')
    chosen_stat, stat_scores = validation_preference(
        val,(BASELINE,*(v.id for v in statistics)),BASELINE)
    chosen_fixed, fixed_scores = validation_preference(
        val,(BASELINE,*(v.id for v in textures)),BASELINE)
    chosen_geom, geom_scores = validation_preference(val,(BASELINE,bilinear,gradient),BASELINE)
    selected = {variant.id:variant for variant in variants}
    # C-D must have nonzero geometry. If none passes the selection rule, its
    # test bed is the smaller radius, preferring the bilinear envelope on ties.
    test_geometry = (chosen_geom if chosen_geom != BASELINE else
                     min((bilinear,gradient),key=lambda key:specs[key]['rho']))
    s,f = selected[chosen_stat],selected[chosen_fixed]
    full_weight = Experiment(width_weight_name(1),test_geometry,s.stat,f.fixed,1.,s.inner,f.texture_sigma)
    widths = [replace(full_weight,id=width_weight_name(ratio),ratio=ratio)
              for ratio in (1.,.5,0.)]
    lock(widths)
    val_c = evaluate_synthetic(data,widths,specs,settings,thresholds,frozen,'validation')
    choose_c, decoupled_scores = validation_preference(
        val_c,tuple(v.id for v in widths),full_weight.id)
    variants += widths
    baseline_only, geometry_only, statistics_only, joint, joint_weighted = COMBINATIONS
    mapping = {baseline_only:BASELINE,geometry_only:chosen_geom}
    if chosen_fixed == BASELINE or chosen_stat == BASELINE:
        mapping[statistics_only] = chosen_fixed if chosen_stat==BASELINE else chosen_stat
    else:
        combined_statistics = replace(full_weight,id=statistics_only,geometry=BASELINE)
        variants.append(combined_statistics)
        lock([combined_statistics])
        val.extend(evaluate_synthetic(data,[combined_statistics],specs,settings,
                                      thresholds,frozen,'validation'))
        mapping[statistics_only] = statistics_only
    mapping[joint] = mapping[statistics_only] if chosen_geom==BASELINE else full_weight.id
    mapping[joint_weighted] = mapping[joint] if chosen_geom==BASELINE else choose_c
    save_csv(output/'synthetic'/'tables'/'validation_defect_matching.csv',val+val_c)
    save_csv(output/'real'/'tables'/'threshold_calibration.csv',calibration)
    save_json(output/'config'/'thresholds_locked.json',{'frozen_v2':frozen,'recalibrated':thresholds})
    save_json(output/'config'/'selection.json',{'bilinear_envelope':bilinear,'gradient_envelope':gradient,
              'bilinear_envelope_screen':bilinear_screen,'gradient_envelope_screen':gradient_screen,
              'feature_selection_rule':'improve paired-new synthetic 1-2 px hits on '
              'validation at no increase in matched normal-pair candidate components',
              'geometry':chosen_geom,'statistics':chosen_stat,'fixed_texture':chosen_fixed,
              'decoupling_test_geometry':test_geometry,'decoupling':choose_c,'combinations':mapping,
              'statistic_scores':stat_scores,'texture_scores':fixed_scores,
              'geometry_scores':geom_scores,'decoupling_scores':decoupled_scores})
    return specs,variants,thresholds,mapping


def write_online_maps(store, output, variant, image, fixed, ca, z, bg, evaluation):
    folder = output/'real'/'statistics'/variant.id/image
    values = {'Fixed_Contrast':fixed['Fixed_Contrast'],
              'Fixed_Sensitivity':fixed['Fixed_Sensitivity'],
              'Fixed_Texture_Scale':fixed['Fixed_Texture_Scale'],
              'Adaptive_Contrast_Scale':ca,
              'Adaptive_Sensitivity_Scale':np.where(evaluation,z,np.nan),
              'Adaptive_Evaluated':evaluation.astype(np.uint8)*255}
    for key,val in bg.items():
        if key == 'Background_Valid':
            values[key] = (evaluation & val).astype(np.uint8)*255
        else:
            values[key] = np.where(evaluation,val,np.float32(np.nan))
    store.maps(folder,values)


def real_run(output, source, model, settings, split, specs, variants, locked, frozen, times):
    rows,regional = [],[]
    store = AssetStore()
    primary = model['Reference']
    regions = region_masks(primary)
    inner = np.ones(primary.shape,bool)
    inner[:6] = inner[-6:] = False
    inner[:,:6] = inner[:,-6:] = False
    care = model['Reference_Zone'] != 0
    textures = {sigma:texture_for(model,sigma)[0] for sigma in dict.fromkeys(
        item.texture_sigma for item in variants if item.fixed==GAUSSIAN_TEXTURE)}
    comparison_settings = {'version':'V3 P0','width_v2_limit_dn':120,
                           'recalibration_data':'8 frozen V2 validation images, three reference ROIs per image',
                           'same_branch_pixel_budget_is_proxy':True,
                           'real_split':'reviewed V2 development regression'}
    save_json(output/'config'/'protocol.json',comparison_settings)
    for item in split:
        if item['role'] != 'test':
            continue
        path = Path(item['path'])
        old = source/'baseline'/'images'/path.stem
        grab = read_tiff(old/'Grab.tif')
        inspection = read_tiff(old/'Inspection.tif')
        residual = read_tiff(old/'Residual_After_Local_Correction.tif')
        source_output = output/'real'/'v2_frozen'/'images'/path.stem
        link_tiffs(old,source_output)
        current_key = None
        cached_metrics = {}
        for variant in variants:
            if current_key != variant.geometry:
                path_bounds = output/'models'/'envelope'/variant.geometry
                bounds = Bounds(read_tiff(path_bounds/'Lg.tif'),read_tiff(path_bounds/'Ug.tif'),
                                read_tiff(path_bounds/'Valid.tif') != 0,
                                read_tiff(path_bounds/'Support.tif'))
                current_key = variant.geometry
            if variant.geometry not in cached_metrics:
                cached_metrics[variant.geometry] = list(region_metrics(
                    inspection,bounds,model,regions,inner))
            region_results = cached_metrics[variant.geometry]
            regional.extend({'experiment':variant.id,'image':path.name,'split':'development_regression',
                             **record} for record in region_results)
            t = {'frozen':frozen,'recalibrated':locked[variant.id]}
            fixed,ca,z,bg,evaluated,outputs,elapsed = detect(
                grab,inspection,residual,model,settings,bounds,variant,t,textures.get(variant.texture_sigma))
            edge = next(row for row in region_results if row['region']=='edge_proxy')
            corner = next(row for row in region_results if row['region']=='corner_proxy')
            allregion = region_results[0]
            write_online_maps(store,output,variant,path.stem,fixed,ca,z,bg,evaluated)
            for mode,(fm,am,final,overlay,candidates) in outputs.items():
                folder = output/'real'/'combined'/variant.id/path.stem/mode
                if variant.id==BASELINE and mode=='frozen':
                    for map_name,new in (('Fixed_Defects',fm.astype(np.uint8)*255),
                                         ('Adaptive_Defects',am.astype(np.uint8)*255),
                                         ('Final_Defects',final),('Defect_Overlay',overlay)):
                        if not np.array_equal(new,read_tiff(old/f'{map_name}.tif')):
                            raise ValueError(f'{path.name}: V3 baseline mask/overlay differs from frozen V2')
                    if not folder.exists():
                        for name in ('Fixed_Defects','Adaptive_Defects','Final_Defects','Defect_Overlay'):
                            store.save(folder/f'{name}.tif',read_tiff(old/f'{name}.tif'))
                    save_csv(folder/'candidates.csv',candidates,CANDIDATE_COLUMNS)
                else:
                    store.maps(folder,{'Fixed_Defects':fm.astype(np.uint8)*255,
                                       'Adaptive_Defects':am.astype(np.uint8)*255,
                                       'Final_Defects':final,'Defect_Overlay':overlay})
                    save_csv(folder/'candidates.csv',candidates,CANDIDATE_COLUMNS)
                rows.append({'experiment_id':variant.id,'image':path.name,
                             'split':'development_regression','threshold_mode':mode,
                             'model_id':variant.geometry,'geometry_mode':specs[variant.geometry]['mode'],
                             'rho_x':specs[variant.geometry].get('rho',0),
                             'rho_y':specs[variant.geometry].get('rho',0),
                             'stat_mode':variant.stat,'beta_geo_ratio':variant.ratio,
                             'valid_fraction':allregion['valid_fraction'],
                             'coverage_edge':edge['coverage'],'coverage_corner':corner['coverage'],
                             'delta_width_p95':allregion['delta_width_p95'],
                             'recall_all':'','recall_1_2px':'','fp_per_die':'',
                             'offline_ms':times[variant.geometry],
                             'peak_memory_mb':peak_resident_mb(),
                             'candidate_count':len(candidates),'candidate_pixels':int(np.count_nonzero(final)),
                             'fixed_only_pixels':int(np.sum(fm & ~am)),
                             'adaptive_only_pixels':int(np.sum(am & ~fm)),
                             'both_pixels':int(np.sum(fm & am)),
                             'evaluated_pixels':int(evaluated.sum()),
                             'fallback_pixels':int(np.sum((bg['Background_Fallback']>0)&evaluated)),
                             **{f'T_{k}':t[mode][k] for k in ('fixed','contrast','z')}, **elapsed})
            print(f'{path.name} {variant.id}: {len(outputs["frozen"][4])} / '
                  f'{len(outputs["recalibrated"][4])} candidates',flush=True)
            del outputs,fixed,ca,z,bg,evaluated
        save_csv(output/'real'/'tables'/'per_image_metrics.csv',rows)
        save_csv(output/'real'/'tables'/'per_region_metrics.csv',regional)
    return rows


def peak_resident_mb():
    if sys.platform != 'win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    import ctypes
    from ctypes import wintypes
    class Memory(ctypes.Structure):
        _fields_ = [('size',wintypes.DWORD),('faults',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('peak_wss','wss','peak_paged','paged',
             'peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    memory = Memory()
    memory.size = ctypes.sizeof(memory)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
    if get_memory(get_process(),ctypes.byref(memory),memory.size):
        return memory.peak_wss/1024**2
    return ''


def summary(output, rows, synth, config_hash, mapping):
    metrics, synthetic = [],[]
    for key in dict.fromkeys((r['experiment_id'],r['threshold_mode']) for r in rows):
        records = [r for r in rows if (r['experiment_id'],r['threshold_mode'])==key]
        fields = ['experiment_id','threshold_mode','model_id','geometry_mode','rho_x','rho_y',
                  'stat_mode','beta_geo_ratio','split','recall_all','recall_1_2px','fp_per_die',
                  'offline_ms']
        record = {k:records[0][k] for k in fields}
        record.update(baseline_config_hash=config_hash,images=len(records),
                      thresholds=json.dumps({k:records[0][k] for k in ('T_fixed','T_contrast','T_z')}),
                      candidate_count=sum(r['candidate_count'] for r in records),
                      online_ms=median(r['online_ms'] for r in records),
                      peak_memory_mb=max(r['peak_memory_mb'] for r in records),
                      **{k:mean(r[k] for r in records if r[k]!='')
                         for k in ('valid_fraction','coverage_edge','coverage_corner','delta_width_p95')})
        metrics.append(record)
    for experiment,regime,domain in dict.fromkeys(
            (r['experiment'],r['threshold_mode'],r['domain']) for r in synth):
        rows = [r for r in synth if (r['experiment'],r['threshold_mode'],r['domain'])==
                 (experiment,regime,domain)]
        micro = [r for r in rows if r['size']<=2]
        synthetic.append({'experiment_id':experiment,'threshold_mode':regime,
                          'injection_domain':domain,'pairs':len(rows),
                          'recall':mean(r['detected'] for r in rows),
                          'recall_1_2px':mean(r['detected'] for r in micro),
                          'paired_new_hit_rate_1_2px':mean(r['paired_new_hit'] for r in micro),
                          'normal_overlap_rate_1_2px':mean(r['normal_overlap'] for r in micro),
                          'normal_pair_components':mean(r['normal_pair_components'] for r in rows),
                          'fixed_peak_retention_median':median(r['fixed_peak_retention'] for r in rows)})
    save_csv(output/'tables'/'benchmark_summary.csv',metrics)
    save_csv(output/'synthetic'/'tables'/'summary.csv',synthetic)
    by_group = []
    for key in dict.fromkeys((r['experiment'],r['threshold_mode'],r['domain'],r['size'],
                              r['polarity'],r['pattern']) for r in synth):
        records = [r for r in synth if (r['experiment'],r['threshold_mode'],r['domain'],r['size'],
                   r['polarity'],r['pattern']) == key]
        by_group.append({**dict(zip(('experiment','mode','domain','size','polarity','pattern'),key)),
                         'hits':sum(r['detected'] for r in records),'pairs':len(records)})
    save_csv(output/'synthetic'/'tables'/'per_region_metrics.csv',by_group)
    save_json(output/'config'/'combination_manifest.json',mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output,source = args.output.resolve(),args.v2.resolve()
    if (output/'config'/'selection.json').exists():
        raise ValueError('Choose a new V3 output directory')
    if not (output/'verification'/'v2_equivalence.csv').is_file():
        raise ValueError('Run aoi_v3.baseline into the output directory first')
    if (len(load_csv(output/'verification'/'v2_equivalence.csv')) != 5 or any(
            r['all_maps_exact']!='True' for r in load_csv(output/'verification'/'v2_equivalence.csv'))):
        raise ValueError('Require an exact V2 equivalence proof for all five regression images')
    for path,d in read_json(output/'verification'/'v2_equivalence_source.json').items():
        if digest(Path(path)) != d:
            raise ValueError(f'Frozen V2 asset changed after verification: {path}')
    cv2.setNumThreads(2)
    settings,frozen,split = frozen_v2(source)
    save_csv(output/'config'/'split_manifest.csv',split)
    save_json(output/'config'/'frozen_v2.json',{'config':asdict(settings),'thresholds':frozen,
              'source':str(source),'baseline_config_hash':sha256(json.dumps(
                  asdict(settings),sort_keys=True).encode()).hexdigest()})
    model = load_model(source/'baseline/reference')
    link_tiffs(source/'baseline/reference',output/'models'/'reference')
    data = synthetic_data(output,settings)
    specs,variants,locked,mapping = split_experiments(output,model,settings,split,frozen,data)
    write_catalog(output,specs,variants)
    save_csv(output/'config'/'experiment_manifest.csv',[{**asdict(v),'geometry_config':json.dumps(
                  specs[v.geometry],sort_keys=True)} for v in variants])
    times = build_geometry(output,model,specs,variants)
    synth = evaluate_synthetic(data,variants,specs,settings,locked,frozen,'locked',output/'synthetic')
    save_csv(output/'synthetic'/'tables'/'defect_matching.csv',synth)
    real = real_run(output,source,model,settings,split,specs,variants,locked,frozen,times)
    from .export_references import export_reference_assets
    export_reference_assets(output)
    config_hash = read_json(output/'config'/'frozen_v2.json')['baseline_config_hash']
    summary(output,real,synth,config_hash,mapping)
    print(f'Completed {len(real)} real and {len(synth)} synthetic rows in {output}',flush=True)


if __name__=='__main__':
    main()
