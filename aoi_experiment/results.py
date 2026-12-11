"""Lossless experiment assets and traceable candidate measurements."""

import csv
from hashlib import blake2b
import json
import os

import cv2
import numpy as np
from PIL import Image


def write_tiff(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    predictor = {317: 3} if array.dtype == np.float32 else {}
    Image.fromarray(array).save(temporary, format='TIFF', compression='tiff_lzw',
                               tiffinfo=predictor)
    temporary.replace(path)


def read_tiff(path):
    with Image.open(path) as image:
        return np.asarray(image)


class AssetStore:
    """Identical maps share their TIFF bytes across experiment folders on NTFS."""

    def __init__(self):
        self._paths = {}

    def save(self, path, array):
        array = np.ascontiguousarray(array)
        digest = blake2b(memoryview(array).cast('B'), digest_size=16).digest()
        key = (array.shape, array.dtype.str, digest)
        if key in self._paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(self._paths[key], path)
        else:
            write_tiff(path, array)
            self._paths[key] = path

    def maps(self, folder, maps):
        for name, values in maps.items():
            self.save(folder / f'{name}.tif', values)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding='utf-8')


def save_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


CANDIDATE_COLUMNS = [
    'candidate', 'x', 'y', 'width', 'height', 'area', 'centroid_x', 'centroid_y',
    'length', 'orientation_deg', 'aspect_ratio', 'polarity', 'source',
    'from_fixed', 'from_adaptive', 'from_both', 'fixed_peak', 'adaptive_contrast_peak',
    'adaptive_z_peak', 'mean_residual', 'review_score', 'review_rank',
]


def component_geometry(labels, area, centers, y, x):
    count = len(area)
    ids = labels[y, x]
    dx = x - centers[ids, 0]
    dy = y - centers[ids, 1]
    vx = np.bincount(ids, weights=dx**2, minlength=count) / np.maximum(area, 1)
    vy = np.bincount(ids, weights=dy**2, minlength=count) / np.maximum(area, 1)
    cov = np.bincount(ids, weights=dx * dy, minlength=count) / np.maximum(area, 1)
    spread = np.hypot(vx - vy, 2 * cov)
    major = np.sqrt(np.maximum(6 * (vx + vy + spread), 1))
    minor = np.sqrt(np.maximum(6 * (vx + vy - spread), 1))
    angle = np.degrees(0.5 * np.arctan2(2 * cov, vx - vy))
    return major, major / minor, angle


def candidate_products(grab, fixed, adaptive, fixed_response, adaptive_response, z,
                       fusion='or', closing=False, residual=None, make_overlay=True,
                       rank_by_area=False):
    if fusion == 'fixed':
        union = fixed
    elif fusion == 'adaptive':
        union = adaptive
    elif fusion == 'and':
        union = fixed & adaptive
    else:
        union = fixed | adaptive
    mask = union.astype(np.uint8) * 255
    if closing:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) | mask
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    y, x = np.nonzero(mask)
    ids = labels[y, x]
    areas = stats[:, cv2.CC_STAT_AREA]
    length, aspect, angle = component_geometry(labels, areas, centers, y, x)

    fixed_seen = np.bincount(ids, weights=fixed[y, x], minlength=count) > 0
    adaptive_seen = np.bincount(ids, weights=adaptive[y, x], minlength=count) > 0
    source_pixels = fixed[y, x] | adaptive[y, x]
    if residual is None:
        residual = np.where(fixed, fixed_response, adaptive_response)
    values = residual[y, x]
    bright = np.bincount(ids, weights=source_pixels & (values > 0), minlength=count)
    dark = np.bincount(ids, weights=source_pixels & (values < 0), minlength=count)
    mean = np.bincount(ids, weights=values, minlength=count) / np.maximum(areas, 1)
    peaks = []
    for response in (fixed_response, adaptive_response, z):
        peak = np.zeros(count, np.float32)
        np.maximum.at(peak, ids, np.abs(response[y, x]))
        peaks.append(peak)
    rows = []
    for index, (left, top, width, height, area) in enumerate(stats[1:], 1):
        cx, cy = centers[index]
        source = 'both' if fixed_seen[index] and adaptive_seen[index] else (
            'fixed' if fixed_seen[index] else 'adaptive')
        polarity = 'dark' if dark[index] > 2 * bright[index] else (
            'bright' if bright[index] > 2 * dark[index] else 'mixed')
        score = int(area) if rank_by_area else (
            length[index] * min(aspect[index], 12) * (2 if polarity == 'dark' else 1))
        rows.append(dict(zip(CANDIDATE_COLUMNS[:-1], (
            index, int(left), int(top), int(width), int(height), int(area), cx, cy,
            length[index], angle[index], aspect[index], polarity, source,
            bool(fixed_seen[index]), bool(adaptive_seen[index]), source == 'both',
            *(float(peak[index]) for peak in peaks), mean[index], score,
        ))))
    rows.sort(key=lambda row: row['review_score'], reverse=True)
    for rank, row in enumerate(rows, 1):
        row['review_rank'] = rank

    overlay = None
    if make_overlay:
        overlay = cv2.cvtColor(grab, cv2.COLOR_GRAY2RGB)
        overlay[y, x] = (255, 48, 48)
        for row in rows:
            left, top, width, height = (row[key] for key in ('x', 'y', 'width', 'height'))
            cv2.rectangle(overlay, (left - 2, top - 2),
                          (left + width + 1, top + height + 1), (255, 230, 40), 1)
    return mask, rows, overlay
