"""Independent oversampled P0 image generator and paired defect fixtures."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np


PATTERNS = ('edge', 'slanted_edge', 'rounded_L', 'circle', 'dummy', 'narrow_gap')
SIZE = 64
SCALE = 8


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    pattern: str
    domain: str
    size: int
    polarity: int
    displacement: float
    direction: float
    orientation: float
    width: int
    contrast: int


def cases():
    for pattern_index, pattern in enumerate(PATTERNS):
        for size, polarity, domain in product((1, 2, 3), (1, -1), ('optical', 'sampled')):
            condition = pattern_index*6+(size-1)*2+int(polarity < 0)
            index = condition*2+int(domain == 'sampled')
            for holdout in (False, True):
                split = 'locked' if holdout else 'validation'
                displacement_phase = (pattern_index+2*size+int(polarity<0)+int(holdout))%6
                orientation_phase = (5*pattern_index+3*size+int(polarity<0)+2*int(holdout))%6
                yield Case(f'{split}_{index:03}', split, pattern, domain, size, polarity,
                           (0,.2,.4,.6,.8,1.)[displacement_phase],
                           ((37+condition*53+(19 if holdout else 0))%360)+.175,
                           (0,15,30,45,60,90)[orientation_phase],
                           (1,2,3,5,8)[condition%5], (5,10,20,30)[(condition//3+int(holdout))%4])


def grid():
    axis = (np.arange(SIZE*SCALE, dtype=np.float32)+.5)/SCALE-SIZE/2
    return np.meshgrid(axis, axis)


def pattern_values(pattern, x, y, orientation, width):
    angle = np.deg2rad(orientation)
    u, v = x*np.cos(angle)+y*np.sin(angle), -x*np.sin(angle)+y*np.cos(angle)
    if pattern in ('edge','slanted_edge'):
        part = u >= 0
    elif pattern == 'rounded_L':
        part = ((u > -width) & (v > -width)) & (
            (u < width) | (v < width)) & (np.hypot(np.minimum(u,0),np.minimum(v,0)) < width)
    elif pattern == 'circle':
        part = (u-12)**2+v**2 <= 12**2
    elif pattern == 'dummy':
        part = (np.abs((u+4)%8-4) <= width/2) & (np.abs((v+4)%8-4) <= width/2)
    elif pattern == 'narrow_gap':
        part = (np.abs(u) >= width/2) & (np.abs(u) <= width/2+3)
    else:
        raise ValueError(pattern)
    return np.where(part, 156, 82).astype(np.float32)


def downsample(image):
    blurred = cv2.GaussianBlur(image, (0,0), sigmaX=.55*SCALE,
                               borderType=cv2.BORDER_REFLECT101)
    return cv2.resize(blurred, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def render(case, radius=None, angle=None):
    """No interpolation call from the envelope code is used to generate inputs."""
    x,y = grid()
    r = case.displacement if radius is None else radius
    phi = np.deg2rad(case.direction if angle is None else angle)
    dx,dy = r*np.cos(phi), r*np.sin(phi)
    ref = downsample(pattern_values(case.pattern,x,y,case.orientation,case.width))
    x,y = x-dx,y-dy
    high = pattern_values(case.pattern,x,y,case.orientation,case.width)
    good = downsample(high)
    if case.domain == 'optical':
        footprint = (np.abs(x) < case.size/2) & (np.abs(y) < case.size/2)
        defect = downsample(high+np.float32(case.polarity*case.contrast)*footprint)
    else:
        defect = good.copy()
        start = SIZE//2-case.size//2
        defect[start:start+case.size,start:start+case.size] += case.polarity*case.contrast
    delta = defect-good
    truth = np.abs(delta) >= max(.02, float(np.max(np.abs(delta)))*.10)
    return ref, good, defect, truth
