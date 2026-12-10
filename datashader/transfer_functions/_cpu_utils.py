import numpy as np
import numba as nb

from datashader.utils import ngjit


@ngjit
def masked_clip_2d(data, mask, lower, upper):
    """
    Clip the elements of an input array between lower and upper bounds,
    skipping over elements that are masked out.

    Parameters
    ----------
    data: np.ndarray
        Numeric ndarray that will be clipped in-place
    mask: np.ndarray
        Boolean ndarray where True values indicate elements that should be
        skipped
    lower: int or float
        Lower bound to clip to
    upper: int or float
        Upper bound to clip to

    Returns
    -------
    None
        data array is modified in-place
    """
    # Selecting between values of the same dtype avoids casting int64 to float64
    bounds = np.empty(2, dtype=data.dtype)
    bounds[0] = lower
    bounds[1] = upper
    lower_cast, upper_cast = bounds[0], bounds[1]
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            # Always writing back lets LLVM vectorize the loop
            val = data[i, j]
            clipped = lower_cast if val < lower else (upper_cast if val > upper else val)
            data[i, j] = val if mask[i, j] else clipped


@nb.jit(nopython=True, nogil=True, cache=True)
def _interp_with_lut(x, xp, fp, lut, g0, inv_step):
    """``np.interp(x, xp, fp)`` for 1D float ``x``, identical to NumPy +/-1 ULP.

    Instead of a binary search per element, the interval is guessed from a
    uniform grid (``lut[k]`` is the last ``xp`` index at or below grid point
    ``k``, where grid point ``k`` is at ``g0 + k / inv_step``) and then
    corrected with exact comparisons, so the guess only affects speed.
    The interpolation mirrors NumPy's implementation, including NaN handling.
    Requires ``len(xp) >= 2``.
    """
    n = len(xp)
    nlut = len(lut)
    out = np.empty(len(x), dtype=np.float64)
    for i in range(len(x)):
        xv = np.float64(x[i])
        if np.isnan(xv):
            out[i] = xv
            continue
        if xv < xp[0]:
            out[i] = fp[0]
            continue
        if xv > xp[n - 1]:
            out[i] = fp[n - 1]
            continue
        if xv == xp[n - 1]:
            out[i] = fp[n - 1]
            continue
        k = int((xv - g0) * inv_step)
        if k < 0:
            k = 0
        elif k >= nlut:
            k = nlut - 1
        j = lut[k]
        if j < 0:
            j = 0
        elif j > n - 2:
            j = n - 2
        while xv < xp[j]:
            j -= 1
        while xv >= xp[j + 1]:
            j += 1
        if xp[j] == xv:
            out[i] = fp[j]
            continue
        slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
        res = slope * (xv - xp[j]) + fp[j]
        if np.isnan(res):
            res = slope * (xv - xp[j + 1]) + fp[j + 1]
            if np.isnan(res) and fp[j] == fp[j + 1]:
                res = fp[j]
        out[i] = res
    return out


@nb.jit(nopython=True, nogil=True, parallel=True, cache=True)
def _interp_rgba(data, xp, fp, left, right, nanval):
    """Map 2D ``data`` to a packed uint32 RGBA image in a single pass.

    Each channel ``c`` is ``np.interp(data, xp, fp[:, c], left[c], right[c])``
    truncated to uint8, with NaN mapped to ``nanval[c]``, matching the result of
    interpolating the channels one at a time and stacking them. ``xp`` must be
    uniformly spaced and strictly increasing with at least two points, so the
    interval is found arithmetically and then corrected with exact comparisons.
    """
    ny, nx = data.shape
    n = len(xp)
    inv_step = (n - 1) / (xp[n - 1] - xp[0])
    out = np.empty((ny, nx), dtype=np.uint32)
    for y in nb.prange(ny):
        for x in range(nx):
            xv = np.float64(data[y, x])
            pixel = np.uint32(0)
            for c in range(4):
                if np.isnan(xv):
                    res = nanval[c]
                elif xv < xp[0]:
                    res = left[c]
                elif xv > xp[n - 1]:
                    res = right[c]
                elif xv == xp[n - 1]:
                    res = fp[n - 1, c]
                else:
                    j = int((xv - xp[0]) * inv_step)
                    if j < 0:
                        j = 0
                    elif j > n - 2:
                        j = n - 2
                    while xv < xp[j]:
                        j -= 1
                    while xv >= xp[j + 1]:
                        j += 1
                    if xp[j] == xv:
                        res = fp[j, c]
                    else:
                        slope = (fp[j + 1, c] - fp[j, c]) / (xp[j + 1] - xp[j])
                        res = slope * (xv - xp[j]) + fp[j, c]
                        if np.isnan(res):
                            res = slope * (xv - xp[j + 1]) + fp[j + 1, c]
                            if np.isnan(res) and fp[j, c] == fp[j + 1, c]:
                                res = fp[j, c]
                v = int(res)
                if v < 0:
                    v = 0
                elif v > 255:
                    v = 255
                pixel |= np.uint32(v) << np.uint32(8 * c)
            out[y, x] = pixel
    return out
