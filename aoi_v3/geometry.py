"""Geometric envelopes and V2-compatible Adaptive normalization."""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .naming import BILINEAR, ELLIPSE, GRADIENT, HESSIAN, NO_EXPANSION, RECTANGLE, TENSOR

@dataclass
class Bounds:
    low: np.ndarray
    high: np.ndarray
    valid: np.ndarray
    support: np.ndarray
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)


def shifted_pair(low, high, valid, dx, dy, start, stop):
    """Evaluate one translation in float bilinear coordinates, including the tile halo."""
    height, width = low.shape
    ix, iy = math.floor(dx), math.floor(dy)
    fx, fy = dx - ix, dy - iy
    x, y = np.arange(width) + ix, np.arange(start, stop) + iy
    lower = np.zeros((stop-start, width), np.float32)
    upper = np.zeros_like(lower)
    supported = np.ones(lower.shape, bool)
    for a, wx in ((0, 1-fx), (1, fx)):
        for b, wy in ((0, 1-fy), (1, fy)):
            weight = wx * wy
            if weight <= 1e-12:
                continue
            xx, yy = x+a, y+b
            xi, yi = xx.clip(0, width-1), yy.clip(0, height-1)
            supported &= ((xx >= 0) & (xx < width))[None, :]
            supported &= ((yy >= 0) & (yy < height))[:, None]
            points = np.ix_(yi, xi)
            ok = valid[points]
            lower += np.float32(weight) * np.where(ok, low[points], 0)
            upper += np.float32(weight) * np.where(ok, high[points], 0)
            supported &= ok
    return lower, upper, supported


def variable_shifted_pair(low, high, valid, dx, dy, start, stop):
    """Bilinear sampling with pixel-dependent offsets, using full-image neighbors."""
    height,width = low.shape
    ix,iy = np.floor(dx).astype(np.int32),np.floor(dy).astype(np.int32)
    fx,fy = dx-ix.astype(np.float32),dy-iy.astype(np.float32)
    x = np.arange(width,dtype=np.int32)[None,:]+ix
    y = np.arange(start,stop,dtype=np.int32)[:,None]+iy
    lo,hi = np.zeros_like(dx),np.zeros_like(dy)
    supported = np.ones(dx.shape,bool)
    for i,wx in ((0,1-fx),(1,fx)):
        for j,wy in ((0,1-fy),(1,fy)):
            xx,yy = x+i,y+j
            xi,yi = xx.clip(0,width-1),yy.clip(0,height-1)
            ok = (xx>=0)&(xx<width)&(yy>=0)&(yy<height)&valid[yi,xi]
            weight = wx*wy
            supported &= ok | (weight<=1e-7)
            lo += weight*np.where(ok,low[yi,xi],0)
            hi += weight*np.where(ok,high[yi,xi],0)
    return lo,hi,supported


def sampled_envelope(low, high, mask, matrix, angles, radii, tile_rows, tensor=None):
    offsets = tuple(matrix @ (r * np.array([np.cos(angle), np.sin(angle)]))
                    for r in radii for angle in np.arange(angles)*2*np.pi/angles)
    lo, hi = low.copy(), high.copy()
    hits = mask.astype(np.int16)
    for start in range(0, low.shape[0], tile_rows):
        stop = min(start + tile_rows, low.shape[0])
        tile = np.s_[start:stop]
        if tensor is not None:
            tx,ty,strength,inv_matrix = tensor
            tx,ty,strength = tx[tile],ty[tile],strength[tile]
        for dx, dy in offsets:
            if tensor is None:
                lower, upper, ok = shifted_pair(low, high, mask, dx, dy, start, stop)
            else:
                projection = strength*(tx*np.float32(dx)+ty*np.float32(dy))
                vx,vy = np.float32(dx)-projection*tx,np.float32(dy)-projection*ty
                px = inv_matrix[0,0]*vx+inv_matrix[0,1]*vy
                py = inv_matrix[1,0]*vx+inv_matrix[1,1]*vy
                limit = np.maximum(np.hypot(px,py),1.)
                lower, upper, ok = variable_shifted_pair(
                    low,high,mask,vx/limit,vy/limit,start,stop)
            ok &= mask[tile]
            hits[tile] += ok
            np.minimum(lo[tile], lower, out=lo[tile], where=ok)
            np.maximum(hi[tile], upper, out=hi[tile], where=ok)
    count = len(offsets)+1
    valid = hits == count
    return Bounds(np.where(valid, lo, low), np.where(valid, hi, high), valid,
                  hits.astype(np.float32)/count)


def supported(mask, kernel):
    return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0) != 0


def tensor_field(reference, mask, sigma_grad, sigma_tensor, energy_floor):
    if not all(math.isfinite(x) and x>0 for x in (sigma_grad,sigma_tensor,energy_floor)):
        raise ValueError('Tensor scales and the energy floor must be positive')
    mask = mask & np.isfinite(reference)
    smooth = cv2.GaussianBlur(np.where(mask,reference,0).astype(np.float32),(0,0),sigma_grad)
    gx = cv2.Scharr(smooth,cv2.CV_32F,1,0,scale=1/32)
    gy = cv2.Scharr(smooth,cv2.CV_32F,0,1,scale=1/32)
    xx,yy,xy = (cv2.GaussianBlur(moment,(0,0),sigma_tensor)
                for moment in (gx*gx,gy*gy,gx*gy))
    energy = np.maximum(xx+yy,0)
    coherence = np.clip(np.hypot(xx-yy,2*xy)/np.maximum(energy,1e-12),0,1)
    theta = .5*np.arctan2(2*xy,xx-yy)
    padding = math.ceil(4*sigma_grad)+1+math.ceil(4*sigma_tensor)
    safe = supported(mask,np.ones((2*padding+1,2*padding+1),np.uint8))
    confidence = np.where(safe,coherence*energy/(energy+energy_floor),0.)
    diagnostics = {'Normal_Angle':np.where(safe,theta,np.nan),
                   'Tensor_Energy':np.where(safe,energy,np.nan),
                   'Tensor_Coherence':np.where(safe,coherence,np.nan),
                   'Direction_Confidence':confidence}
    return -np.sin(theta),np.cos(theta),confidence,diagnostics


def gradient_delta(values, matrix, smooth_sigma, second_order=False):
    x = cv2.Scharr(values, cv2.CV_32F, 1, 0, scale=1/32)
    y = cv2.Scharr(values, cv2.CV_32F, 0, 1, scale=1/32)
    a, b = matrix[0].astype(np.float32)
    c, d = matrix[1].astype(np.float32)
    delta = np.hypot(a*x+c*y, b*x+d*y)
    if second_order:
        hxx = cv2.filter2D(values,cv2.CV_32F,np.array([[1,-2,1]],np.float32))
        hyy = cv2.filter2D(values,cv2.CV_32F,np.array([[1],[-2],[1]],np.float32))
        hxy = cv2.filter2D(values,cv2.CV_32F,
                           np.array([[1,0,-1],[0,0,0],[-1,0,1]],np.float32)/4)
        xx = a*a*hxx+2*a*c*hxy+c*c*hyy
        yy = b*b*hxx+2*b*d*hxy+d*d*hyy
        xy = a*b*hxx+(a*d+b*c)*hxy+c*d*hyy
        # Largest absolute eigenvalue of the symmetric A.T @ H @ A matrix.
        delta += .25*(np.abs(xx+yy)+np.hypot(xx-yy,2*xy))
    if smooth_sigma > 0:
        delta = np.maximum(delta, cv2.GaussianBlur(delta, (0, 0), smooth_sigma))
    return delta


def envelope(reference, low, high, mask, mode, rho=0, *, matrix=None, angles=16,
             radii=(.5, 1.), source='bounds', smooth_sigma=0, tile_rows=192,
             eta=.3, sigma_grad=.8, sigma_tensor=1.2, tensor_energy_floor=25.):
    low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
    mask = np.asarray(mask, bool) & np.isfinite(low) & np.isfinite(high)
    if np.any(low[mask] > high[mask]):
        raise ValueError('Invalid base envelope')
    if not math.isfinite(rho) or rho<0:
        raise ValueError('Radius must be finite and nonnegative')
    matrix = np.eye(2)*rho if matrix is None else np.asarray(matrix, np.float64)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError('A must be a finite 2x2 displacement matrix')
    if mode == NO_EXPANSION or (mode in (BILINEAR,TENSOR,GRADIENT,HESSIAN) and not matrix.any()):
        return Bounds(low, high, mask, mask.astype(np.float32))
    if mode in (BILINEAR,TENSOR):
        if angles < 4 or angles % 2 or not radii or not all(0 < r <= 1 for r in radii):
            raise ValueError('Use an even direction count and radii in (0,1]')
        if mode == TENSOR:
            if not 0<=eta<=1:
                raise ValueError('Tensor anisotropy strength must be in [0, 1]')
            if eta and np.linalg.cond(matrix)<=1e6:
                tx,ty,confidence,diag = tensor_field(
                    reference,mask,sigma_grad,sigma_tensor,tensor_energy_floor)
                tensor = (tx,ty,np.float32(eta)*confidence,np.linalg.inv(matrix).astype(np.float32))
                bounds = sampled_envelope(low,high,mask,matrix,angles,radii,tile_rows,tensor)
                bounds.diagnostics = diag
                return bounds
        return sampled_envelope(low, high, mask, matrix, angles, radii, tile_rows)
    if mode in (GRADIENT,HESSIAN):
        second_order = mode == HESSIAN
        if source == 'bounds':
            down, up = (gradient_delta(np.where(mask, a, 0), matrix, smooth_sigma,second_order)
                        for a in (low, high))
        elif source == 'reference':
            down = up = gradient_delta(np.where(mask, reference, 0), matrix, smooth_sigma,second_order)
        else:
            raise ValueError(source)
        radius = 1 + math.ceil(4*smooth_sigma)
        safe = supported(mask, np.ones((2*radius+1, 2*radius+1), np.uint8))
        lo, hi = low-down, high+up
    elif mode in (RECTANGLE, ELLIPSE):
        shape = cv2.MORPH_RECT if mode == RECTANGLE else cv2.MORPH_ELLIPSE
        r = int(rho)
        kernel = cv2.getStructuringElement(shape, (2*r+1, 2*r+1))
        safe = supported(mask, kernel)
        lo = cv2.erode(np.where(mask, low, np.inf), kernel)
        hi = cv2.dilate(np.where(mask, high, -np.inf), kernel)
    else:
        raise ValueError(mode)
    return Bounds(np.where(safe, lo, low), np.where(safe, hi, high), safe,
                  safe.astype(np.float32))


def adaptive_normalization(stat_width, geo_width, ratio, c0=1.5, alpha=.08,
                           width_limit=120):
    """Return the width and denominator after the V2 width clamp."""
    if c0 <= 0 or alpha < 0 or ratio < 0 or width_limit <= 0:
        raise ValueError('Invalid Adaptive normalization parameters')
    width = np.clip(stat_width + np.float32(ratio)*geo_width, 0, width_limit)
    return width, c0+alpha*width


def adaptive_contrast(residual, stat_width, geo_width, ratio, c0=1.5, alpha=.08,
                      width_limit=120):
    """Apply V2's width clamp after weighting, preserving the full-weight path."""
    _, denominator = adaptive_normalization(stat_width, geo_width, ratio, c0, alpha, width_limit)
    return residual/denominator
