"""Use the frozen V2 photometry and postprocessing with the V3 P0 modules."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from aoi_experiment.core import fixed_maps
from aoi_experiment.local import adaptive_contrast as v2_contrast
from aoi_experiment.local import annular_statistics, significant
from aoi_experiment.results import candidate_products
from .geometry import adaptive_contrast
from .statistics import kernel_for, weighted_moments
from .naming import BASELINE, GAUSSIAN_TEXTURE, V2_BACKGROUND, V2_TEXTURE


@dataclass(frozen=True)
class Experiment:
    id: str
    geometry: str = BASELINE
    stat: str = V2_BACKGROUND
    fixed: str = V2_TEXTURE
    ratio: float = 1.
    inner: float = 2.
    texture_sigma: float = 2.


def texture_for(model, sigma):
    kernel, fast = kernel_for(GAUSSIAN_TEXTURE, sigma=sigma)
    stats = weighted_moments(model['Reference'], model['Reference_Zone'] != 0, kernel, fast)
    return np.where(stats.valid, stats.std, model['Texture_Scale']), stats


def contrasts(inspection, residual, model, settings, bounds, variant, texture=None):
    care = model['Reference_Zone'] != 0
    width = bounds.high-bounds.low
    model_view = {**model, 'Reference_Minimum': bounds.low,
                  'Reference_Maximum': bounds.high, 'W_Reference': width}
    if variant.fixed == GAUSSIAN_TEXTURE:
        model_view['Texture_Scale'] = texture
    fixed = fixed_maps(inspection, model_view, settings)
    if variant.ratio == 1:
        contrast = v2_contrast(residual, model_view, settings.width)
    else:
        contrast = adaptive_contrast(residual, model['W_Reference'],
                                     (model['Reference_Minimum']-bounds.low) +
                                     (bounds.high-model['Reference_Maximum']), variant.ratio)
    return fixed, np.where(care, contrast, np.nan)


def background(contrast, care, settings, variant, centers=None):
    kwargs = dict(centers=centers)
    if variant.stat == V2_BACKGROUND:
        maps = annular_statistics(contrast, settings.outer, settings.inner, 'mad', 0, **kwargs)
        maps['Background_Valid'] = maps['Background_Support'] > 0
        maps['Background_Neff'] = maps['Background_Support']
        return maps
    kernel, fast = kernel_for(variant.stat, inner=variant.inner)
    stats = weighted_moments(contrast, care, kernel, fast)
    fallback = care & ~stats.valid
    if centers is not None:
        missing = ~stats.valid[centers]
        points = centers[0][missing], centers[1][missing]
        fallback[:] = False
        fallback[points] = True
    else:
        points = np.nonzero(fallback)
    used = stats.valid.copy()
    support_for_z = np.where(stats.valid, stats.neff, 0).astype(np.float32)
    std, mean = stats.std, stats.mean
    if points[0].size:
        v2 = annular_statistics(contrast, settings.outer, settings.inner, 'mad', 0, centers=points)
        usable = v2['Background_Support'][points] > 0
        points = points[0][usable], points[1][usable]
        std[points] = v2['Background_Raw_Scale'][points]
        mean[points] = v2['Background_Location'][points]
        used[points] = True
        support_for_z[points] = v2['Background_Support'][points]
    # Threshold scaling uses count-like support, not normalized kernel mass.
    return {'Background_Location': mean, 'Background_Raw_Scale': std,
            'Background_Support': support_for_z, 'Background_Kernel_Mass': stats.support,
            'Background_Neff': stats.neff, 'Background_Valid': used,
            'Background_Fallback': fallback.astype(np.float32)}


def gates(fixed, contrast, response, valid, thresholds):
    f = fixed['Fixed_Score'] > thresholds['fixed']
    a = valid & (np.abs(contrast) > thresholds['contrast']) & (np.abs(response) > thresholds['z'])
    return f, a


def detect(grab, inspection, residual, model, settings, bounds, variant, regimes,
           texture=None, centers=None):
    start = perf_counter()
    care = model['Reference_Zone'] != 0
    fixed, contrast = contrasts(inspection, residual, model, settings, bounds, variant, texture)
    fixed_time = perf_counter() - start
    if centers is None:
        tc = min(record['contrast'] for record in regimes.values())
        tf = min(record['fixed'] for record in regimes.values())
        evaluate = care & ((np.abs(contrast) > tc) | (fixed['Fixed_Score'] > tf))
        centers = np.nonzero(evaluate)
    else:
        evaluate = np.zeros(care.shape, bool)
        evaluate[centers] = True
    start_stats = perf_counter()
    maps = background(contrast, care, settings, variant, centers)
    _, score = significant(contrast, maps, next(iter(regimes.values()))['floor'])
    stats_time = perf_counter() - start_stats
    outputs = {}
    base_residual = inspection-model['Reference']
    start_post = perf_counter()
    for label, thresholds in regimes.items():
        fm, am = gates(fixed, contrast, score, maps['Background_Valid'] & evaluate, thresholds)
        fm &= care
        final, rows, overlay = candidate_products(grab, fm, am, fixed['Fixed_Contrast'], contrast,
                                                  score, rank_by_area=True, residual=base_residual)
        outputs[label] = (fm, am, final, overlay, rows)
    return (fixed, contrast, score, maps, evaluate, outputs,
            {'response_ms': 1000*fixed_time, 'statistics_ms': 1000*stats_time,
             'postprocess_ms': 1000*(perf_counter()-start_post),
             'online_ms': 1000*(perf_counter()-start)})


def region_masks(reference):
    """Deterministic region proxies for unlabeled real images."""
    gx = cv2.Sobel(reference, cv2.CV_32F, 1, 0, scale=1/8)
    gy = cv2.Sobel(reference, cv2.CV_32F, 0, 1, scale=1/8)
    pooled = [cv2.boxFilter(a, -1, (5, 5)) for a in (gx*gx, gy*gy, gx*gy)]
    total = pooled[0]+pooled[1]
    secondary = .5*(total-np.hypot(pooled[0]-pooled[1], 2*pooled[2]))
    corner = (secondary > 4) & (total > 16)
    edge = (np.hypot(gx, gy) > 6) & ~corner
    flat = (total < 4)
    return {'all': np.ones(reference.shape, bool), 'edge_proxy': edge,
            'corner_proxy': corner, 'flat_proxy': flat,
            'other': ~(edge | corner | flat)}
