"""Shared machine-readable names and Chinese labels for V3 experiments."""

from pathlib import Path

from aoi_experiment.results import save_csv

BASELINE = 'v2_baseline'
BILINEAR = 'bilinear_shift'
TENSOR = 'structure_tensor_guided_shift'
GRADIENT = 'first_order_gradient'
HESSIAN = 'second_order_hessian'
RECTANGLE = 'rectangular_morphology'
ELLIPSE = 'elliptical_morphology'
NO_EXPANSION = 'none'
V2_TEXTURE = 'v2_box_texture_std'
V2_BACKGROUND = 'v2_square_ring_mad'
GAUSSIAN_TEXTURE = 'gaussian_texture_std'
SOFT_RING = 'soft_gaussian_ring_std'
HARD_RING = 'hard_gaussian_ring_std'

RECTANGLE_1PX = 'rectangular_envelope_radius_1px'
ELLIPSE_1PX = 'elliptical_envelope_radius_1px'
SOFT_RING_EXPERIMENT = 'adaptive_soft_gaussian_ring_std'
COMBINATIONS = ('baseline_only', 'baseline_with_geometry', 'baseline_with_statistics',
                'geometry_and_statistics', 'geometry_statistics_and_width_weighting')


def decimal_slug(value):
    return str(float(value)).replace('.', 'p')


def envelope_name(mode, radius):
    return f'{mode}_envelope_radius_{decimal_slug(radius)}px'


def sampling_name(radius, directions, rings):
    return f'{envelope_name(BILINEAR, radius)}_{directions}directions_{rings}rings'


def gradient_name(radius, source, sigma):
    smoothing = 'unsmoothed' if not sigma else f'peak_sigma_{decimal_slug(sigma)}px'
    return f'{envelope_name(GRADIENT, radius)}_{source}_{smoothing}'


def texture_name(sigma):
    return f'fixed_gaussian_texture_std_sigma_{decimal_slug(sigma)}px'


def hard_ring_name(inner):
    return f'adaptive_hard_gaussian_ring_std_inner_radius_{decimal_slug(inner)}px'


def width_weight_name(ratio):
    return f'adaptive_geometric_width_alpha_ratio_{decimal_slug(ratio)}'


def geometry_label(spec):
    mode = spec['mode']
    if mode == NO_EXPANSION:
        return 'V2 基线（原始统计包络与方环窗 MAD）'
    radius = spec['rho']
    if mode in (RECTANGLE, ELLIPSE):
        shape = '矩形' if mode == RECTANGLE else '椭圆'
        return f'{shape}形态学包络（半径 {radius:g} px）'
    if mode == BILINEAR:
        details = (f'，{spec["angles"]} 方向、{len(spec["radii"])} 环'
                   if 'angles' in spec else '')
        return f'双线性位移采样包络（半径 {radius:g} px{details}）'
    source = '中心参考图求导' if spec.get('source') == 'reference' else '上下界分别求导'
    sigma = spec.get('smooth_sigma', 0)
    smoothing = f'，保峰平滑 σ={sigma:g} px' if sigma else '，不平滑'
    return f'一阶梯度解析包络（半径 {radius:g} px，{source}{smoothing}）'


def experiment_label(variant, specs):
    if variant.id == width_weight_name(variant.ratio):
        return (f'Adaptive 几何宽度权重（β_geo/α={variant.ratio:g}，'
                f'{geometry_label(specs[variant.geometry])}）')
    labels = []
    if variant.stat == SOFT_RING:
        labels.append('Adaptive 双高斯软环窗标准差（外 σ=4 px，内 σ=1 px）')
    if variant.stat == HARD_RING:
        labels.append(f'Adaptive 硬中空高斯环窗标准差（内半径 {variant.inner:g} px，'
                      '外半径 9 px，σ=4 px）')
    if variant.fixed == GAUSSIAN_TEXTURE:
        labels.append(f'Fixed 高斯加权纹理标准差（σ={variant.texture_sigma:g} px）')
    return ' + '.join(labels) if labels else geometry_label(specs[variant.geometry])


def write_catalog(output: Path, specs, variants):
    labels = {name: geometry_label(spec) for name, spec in specs.items()}
    labels.update({variant.id: experiment_label(variant, specs) for variant in variants})
    save_csv(output/'tables'/'experiment_names.csv', [
        {'experiment_id': key, 'experiment_name_zh': label} for key, label in labels.items()
    ])
