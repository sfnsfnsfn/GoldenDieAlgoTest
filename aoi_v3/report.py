"""Write the Chinese V3 report and result index from saved experiment tables."""

import argparse
from collections import defaultdict
from pathlib import Path

from aoi_experiment.verify import rows_in
from .baseline import read_json
from .naming import BASELINE, SOFT_RING_EXPERIMENT, hard_ring_name, width_weight_name


def make_index():
    return """# V3 实验结果索引

| 需要查找的内容 | 入口 |
|---|---|
| 实验结论及指标口径 | [实验报告](comparison_report.md) |
| 每个算法的 Golden、训练 Sigma、补偿后包络、纹理尺度 | [逐算法参考图](real/references/) · [目录清单](real/tables/reference_assets.csv) |
| 每张实拍图的光度补偿参考图、局部增益、偏置、背景 Sigma | [逐算法参考图](real/references/) 下的 `<算法名>/per_image/<图名>/` |
| 只在验证区域试过的几何参数 | [验证区域参考图](real/validation_reference_rois/) |
| 实拍候选掩膜和叠加图 | [实拍检测图](real/combined/) · [实拍统计表](real/tables/) |
| 合成输入、真值掩膜及检测结果 | [合成输入](synthetic/inputs/) · [合成检测图](synthetic/combined/) · [合成统计表](synthetic/tables/) |
| 所有实验配置和名称 | [配置清单](config/) · [中文名称](tables/experiment_names.csv) · [新旧编号对照](tables/legacy_name_crosswalk.csv) |
| 基础训练模型和全尺寸几何包络 | [基础训练参考图](models/reference/) · [全尺寸几何包络](models/envelope/) |
| V2 一致性、测试和导出核验 | [核验记录](verification/) |
"""


def same_working_point(root):
    rows = rows_in(root/'tables'/'benchmark_summary.csv')
    frozen = {row['experiment_id']:row for row in rows if row['threshold_mode']=='frozen'}
    fitted = {row['experiment_id']:row for row in rows if row['threshold_mode']=='recalibrated'}
    return frozen,fitted


def paired_results(root):
    grouped = defaultdict(list)
    for row in rows_in(root/'synthetic'/'tables'/'defect_matching.csv'):
        if row['threshold_mode']=='recalibrated':
            grouped[row['experiment'],row['domain']].append(row)
    results = {}
    for key,rows in grouped.items():
        micro = [r for r in rows if int(r['size'])<=2]
        results[key] = {'micro_cases':len(micro),
                        'overlaps':sum(int(r['detected']) for r in micro),
                        'new_hits':sum(int(r['paired_new_hit']) for r in micro),
                        'normal_components':sum(int(r['normal_pair_components']) for r in rows),
                        'pairs':len(rows)}
    return results


def combined_pairs(results, name):
    groups = [results[name,kind] for kind in ('optical','sampled')]
    return (sum(g['new_hits'] for g in groups),sum(g['micro_cases'] for g in groups),
            sum(g['normal_components'] for g in groups)/sum(g['pairs'] for g in groups))


def write_report(root):
    root = Path(root)
    audit = read_json(root/'verification'/'output_validation.json')
    ref = read_json(root/'verification'/'reference_export_validation.json')
    selection = read_json(root/'config'/'selection.json')
    ordered = [row['id'] for row in rows_in(root/'config'/'experiment_manifest.csv')]
    labels = {row['experiment_id']:row['experiment_name_zh']
              for row in rows_in(root/'tables'/'experiment_names.csv')}
    labels = {key:label.replace('Fixed ', '固定分支 · ').replace('Adaptive ', '自适应分支 · ')
              for key,label in labels.items()}
    labels[BASELINE] = 'V2 基线（原始统计包络、方形中空窗口 MAD）'
    for ratio, name in ((1.,'几何包络宽度按全权重计入'),(.5,'几何包络宽度按半权重计入'),
                        (0.,'自适应分支仅使用统计包络宽度')):
        labels[width_weight_name(ratio)] = name
    frozen,fitted = same_working_point(root)
    paired = paired_results(root)
    bilinear = selection['bilinear_envelope']
    gradient = selection['gradient_envelope']
    switches = tuple(selection['combinations'].values())
    baseline_retained = all(name==BASELINE for name in switches)
    baseline_hits, micro_count, baseline_normal = combined_pairs(paired, BASELINE)
    bilinear_hits, _, _ = combined_pairs(paired,bilinear)
    gradient_hits, _, _ = combined_pairs(paired,gradient)
    hard_hits, _, hard_normal = combined_pairs(paired,hard_ring_name(3))
    soft_hits, _, soft_normal = combined_pairs(paired,SOFT_RING_EXPERIMENT)
    widths = [combined_pairs(paired,width_weight_name(ratio)) for ratio in (1.,.5,0.)]
    lines = [
        '# V3 第一阶段 AOI 缺陷检测实验报告','',
        '## 1. 实验结论','',
        ('**本轮选型保留 V2 基线。** 合成验证集要求新增缺陷命中数上升，同时无缺陷对照图的候选连通域数'
         '不增加。按这项规则，几何包络和局部统计的候选配置均未进入最终组合。'
         if baseline_retained else '最终组合及对应配置见[组合清单](config/combination_manifest.json)。'),
        '',
        f'- **几何包络扩张。** 双线性位移采样和一阶梯度近似使实拍边缘区域内的包络覆盖率由 '
        f'{float(frozen[BASELINE]["coverage_edge"]):.1%} 升至 '
        f'{float(frozen[bilinear]["coverage_edge"]):.1%} 和 '
        f'{float(frozen[gradient]["coverage_edge"]):.1%}。在 {micro_count} 组合成小缺陷锁定样本中，'
        f'新增命中由 V2 的 {baseline_hits} 组降至 {bilinear_hits} 组和 {gradient_hits} 组。'
        '这组结果说明包络扩大后，一部分小缺陷响应也会落入允许范围。',
        f'- **局部统计。** 固定分支改用高斯纹理尺度后，合成结果与基线基本一致。双高斯软环窗在锁定样本上'
        f'新增命中 {soft_hits}/{micro_count} 组，无缺陷对照图平均候选数为 {soft_normal:.2f}。'
        f'硬中空高斯环窗的内半径取 3 px 时，锁定样本新增命中为 {hard_hits}/{micro_count} 组，'
        f'平均候选数为 {hard_normal:.2f}，V2 分别为 {baseline_hits}/{micro_count} 组和 {baseline_normal:.2f}。'
        '该硬环窗在较早的验证集上增加了候选数，两组数据的结论尚不一致。',
        f'- **自适应分支的几何包络宽度权重。** 在同一双线性位移包络下，权重比例取 1、0.5、0 时，'
        f'锁定样本新增命中依次为 {widths[0][0]}、{widths[1][0]}、{widths[2][0]} 组，'
        f'无缺陷对照图平均候选数依次为 {widths[0][2]:.2f}、{widths[1][2]:.2f}、{widths[2][2]:.2f}。'
        '半权重在该组对照中恢复了部分小缺陷响应，且候选数低于不计几何宽度时的结果。','',
        '5 张实拍图均为已查看的开发回归图，缺少人工标注。实拍结果只用于比较覆盖、候选量和耗时，'
        '召回率、精确率及每片 Die 的误报数留空。','',
        '## 2. 数据、阈值与比较条件','',
        'V3 沿用 V2 的参考图和光度补偿。V2 用 33 张图建模，另留 8 张用于阈值标定。划分数据时，'
        '训练目录里与 5 张待测图相同的副本不参与建模或验证。'
        '合成数据按验证和锁定评估分开，每组有 72 对正常图与带缺陷图，两种注入方式各占一半。'
        '合成样本覆盖多类图案、位移、尺寸与极性组合。光学采样采用 8 倍超采样、点扩散函数模糊及像素面积积分，'
        '本轮未额外模拟噪声和工艺尺寸涨缩。','',
        '- **沿用 V2 阈值。** 所有配置使用基线的固定分支阈值、自适应对比度阈值和显著性阈值。',
        '- **按配置重新标定阈值。** 每个配置使用同一批验证图和同一组参考图选定区域，将固定分支阈值和自适应'
        '对比度阈值分别调到约 0.1% 的候选像素比例。自适应显著性阈值保持为 3。固定分支在裁剪区域标定与整图'
        '检测时共用全图纹理中位数。0.1% 是未标注验证图上的选阈值目标。','',
        '几何半径在合成验证集上筛选。对不超过 0.4 px 的模拟位移，目标是保留 1 px 椭圆形态学包络相对 V2'
        '所增加的边缘覆盖率的 90%，再取达标的最小测试半径。双线性采样和一阶梯度近似均选出 0.6 px。'
        '0.4 px 是模拟输入的位移范围，0.6 px 是参考包络的搜索半径。'
        ' [配置与数据清单](config/) · [阈值标定记录](real/tables/threshold_calibration.csv)','',
        '## 3. 实拍结果','',
        '**边缘区域包络覆盖率**指参考图上按梯度强度选出的边缘区域内，光度对齐后的待测灰度落入'
        '最终参考包络上下界的像素比例。计算时排除角点区域与图像外围，表中为 5 张待测图的均值。'
        '**包络增宽 P95** 先对每张图算包络宽度增量的第 95 百分位，再取 5 张图的均值，单位为灰度级 DN。'
        '**候选数**是 5 张图的最终掩膜连通域数之和。在线耗时为 5 张图的中位数，包含两套阈值判定与后处理，'
        '使用已生成的 V2 光度补偿结果。','',
        '| 算法配置 | 沿用 V2 阈值的候选数 | 重新标定后的候选数 | 边缘区域包络覆盖率 | 包络增宽 P95（DN） | 在线耗时（ms/图） |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name in ordered:
        a,b = frozen[name],fitted[name]
        lines.append(f'| {labels[name]} | {int(a["candidate_count"]):,} | {int(b["candidate_count"]):,} | '
                     f'{float(a["coverage_edge"]):.2%} | {float(a["delta_width_p95"]):.3f} | '
                     f'{float(a["online_ms"]):.1f} |')
    lines += ['', '[逐图统计](real/tables/per_image_metrics.csv) · '
              '[分区统计](real/tables/per_region_metrics.csv) · [检测掩膜和叠加图](real/combined/)','',
              '## 4. 合成小缺陷结果','',
              '**命中**指带缺陷图的融合掩膜与注入缺陷足迹有像素重叠。**新增命中**要求重叠位置至少有'
              '一个像素在配对的无缺陷图上未被检出。无缺陷图与带缺陷图使用相同的图案和位移。'
              '下表使用重新标定后的阈值，分别列出 1–2 px 缺陷的命中组数和新增命中组数。'
              '无缺陷图平均候选数按锁定集 72 个配对中的无缺陷样本计算。两种注入方式共用同一无缺陷底图。','',
              '| 算法配置 | 光学采样前注入 命中 / 新增命中（24 组） | 采样后灰度注入 命中 / 新增命中（24 组） | 无缺陷图平均候选数 |',
              '|---|---:|---:|---:|']
    for name in ordered:
        a,b = paired[name,'optical'],paired[name,'sampled']
        _,_,normal = combined_pairs(paired,name)
        lines.append(f'| {labels[name]} | {a["overlaps"]} / {a["new_hits"]} | '
                     f'{b["overlaps"]} / {b["new_hits"]} | {normal:.2f} |')
    lines += ['', '[合成结果汇总](synthetic/tables/summary.csv) · '
              '[逐缺陷匹配记录](synthetic/tables/defect_matching.csv) · [合成输入和真值](synthetic/inputs/)','',
              '## 5. 参考图、补偿结果和术语','',
              '每个全尺寸配置都有独立的参考图目录。训练阶段及参数配置决定的图放在算法目录中。'
              '随待测图变化的光度补偿和背景统计放在该目录的 per_image 子目录中。','',
              '| 文件 | 物理或计算含义 |',
              '|---|---|',
              '| Reference.tif | Golden 参考图，33 张经几何配准和全局光度对齐的训练图的逐像素灰度中位数。 |',
              '| Sigma_Reference.tif | 同一像素位置的训练灰度相对其中位数的绝对偏差中位数（MAD），再乘 1.4826。单位为 DN。 |',
              '| Statistical_Reference_Minimum / Maximum | 原始统计包络下界和上界，为训练图的逐像素 P05 和 P95。 |',
              '| Reference_Minimum / Maximum | 该配置的最终包络下界和上界，固定分支用这两张图计算超界残差。 |',
              '| Texture_Scale.tif | 固定分支实际使用的参考图局部灰度标准差，单位为 DN。名称里的高斯 σ（px）表示空间窗口尺度。 |',
              '| Adaptive_Normalization_Denominator.tif | 局部补偿后残差的归一化分母，单位为 DN。权重比例 0.5 表示自适应分支按统计包络宽度系数的一半计入附加几何宽度。 |',
              '| per_image/…/Compensated_Reference.tif | 当前待测图的光度补偿参考，等于局部增益乘 Golden 再加局部偏置。此处沿用 V2 的局部偏置模式，增益固定为 1。 |',
              '| per_image/…/Adaptive_Background_Sigma[_Effective].tif | 自适应分支在该待测图上估计的归一化残差背景尺度，无量纲。Effective 表示应用噪声地板后的值。未计算背景的位置为 NaN。 |','',
              f'已导出 {ref["full_die_experiments"]} 套全尺寸参考图、'
              f'{ref["full_die_compensation_sets_verified"]} 套逐图补偿结果，以及 '
              f'{ref["validation_roi_reference_sets"]} 套验证区域参考图。'
              '相同内容的文件在各算法目录中可直接打开。'
              ' [逐算法参考图](real/references/) · [参考图目录清单](real/tables/reference_assets.csv) · '
              '[验证区域参考图](real/validation_reference_rois/)','',
              '## 6. 一致性与验收','',
              f'所有 V3 模块关闭后，5 张图的 {audit["v2_pixel_identical_maps"]} 张输出与原 V2 逐像素一致。'
              f'参考图导出核对了 {ref["full_die_compensation_sets_verified"]} 套补偿数据，'
              '用保存的补偿参考图和归一化分母可以复算原来的残差及自适应对比度。'
              '所有图像采用 LZW TIFF，计算图为 float32。'
              ' [整轮核验](verification/output_validation.json) · '
              '[参考图导出核验](verification/reference_export_validation.json)']
    (root/'comparison_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (root/'README.md').write_text(make_index(),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    write_report(parser.parse_args().output)
