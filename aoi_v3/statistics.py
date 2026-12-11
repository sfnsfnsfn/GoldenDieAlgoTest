"""P0 Gaussian texture and supported radial background statistics."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .naming import GAUSSIAN_TEXTURE, HARD_RING, SOFT_RING

@dataclass
class Moments:
    mean: np.ndarray
    std: np.ndarray
    valid: np.ndarray
    support: np.ndarray
    neff: np.ndarray


def gaussian_1d(sigma):
    return cv2.getGaussianKernel(2*math.ceil(3*sigma)+1, sigma, cv2.CV_64F).ravel()


def convolve(image, kernel):
    return cv2.filter2D(image, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT)


def separate(image, kernel):
    return cv2.sepFilter2D(image, cv2.CV_64F, kernel, kernel, borderType=cv2.BORDER_CONSTANT)


def kernel_for(mode, sigma=4, inner=2, outer=9):
    if mode == GAUSSIAN_TEXTURE:
        gaussian = gaussian_1d(sigma)
        return np.outer(gaussian, gaussian), lambda image: separate(image, gaussian)
    if mode == SOFT_RING:
        go, gi = gaussian_1d(sigma), gaussian_1d(1.)
        pad = (len(go)-len(gi))//2
        coefficient = (go[len(go)//2]/gi[len(gi)//2])**2
        kernel = np.outer(go, go)-coefficient*np.pad(np.outer(gi,gi), pad)
        if coefficient >= 1 or kernel.min() < -1e-12:
            raise ValueError('Invalid soft annulus')
        kernel = np.maximum(kernel, 0)
        kernel[len(go)//2, len(go)//2] = 0
        return kernel/kernel.sum(), lambda x: (
            separate(x, go)-coefficient*separate(x, gi))/(1-coefficient)
    if mode == HARD_RING and 0 <= inner < outer and sigma > 0:
        y, x = np.mgrid[-outer:outer+1, -outer:outer+1]
        distance = x*x+y*y
        kernel = np.where((inner**2 < distance) & (distance <= outer**2),
                          np.exp(-distance/(2*sigma*sigma)), 0)
        return kernel/kernel.sum(), None
    raise ValueError(f'Invalid statistics configuration: {mode}')


def weighted_moments(image, mask, kernel, fast=None, min_support=.5, min_neff=16):
    image = np.asarray(image, np.float64)
    mask = np.asarray(mask, bool) & np.isfinite(image)
    values = np.where(mask, image, 0.)
    indicator = mask.astype(np.float64)
    if kernel.min() < 0 or not np.isclose(kernel.sum(), 1):
        raise ValueError('Kernel must be nonnegative with unit mass')
    filt = fast or (lambda x: convolve(x, kernel))
    support = np.maximum(filt(indicator), 0)
    first = filt(values)
    second = np.maximum(filt(values*values), 0)
    weight_sq = np.maximum(convolve(indicator, kernel**2), 0)
    neff = np.divide(support**2, weight_sq, where=weight_sq > 1e-20,
                     out=np.zeros_like(support))
    valid = mask & (support >= min_support) & (neff >= min_neff)
    mean = np.divide(first, support, where=valid, out=np.full_like(first, np.nan))
    variance = np.divide(second, support, where=valid, out=np.full_like(first, np.nan))-mean**2
    std = np.sqrt(np.maximum(variance, 0))
    return Moments(mean.astype(np.float32), std.astype(np.float32), valid,
                   support.astype(np.float32), neff.astype(np.float32))
