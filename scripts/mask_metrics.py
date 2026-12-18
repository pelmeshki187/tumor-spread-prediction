"""Binary masks on one physical grid. Coordinates in millimetres."""
import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import cdist


def geometry(mask, affine):
    mask = np.asarray(mask)
    affine = np.asarray(affine, dtype=float)
    if mask.ndim != 3 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected binary 3D mask")
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1]) or np.linalg.matrix_rank(affine) != 4):
        raise ValueError("Invalid physical grid")
    mask = mask.astype(bool)
    matrix = affine[:3, :3]
    volume = float(mask.sum() * abs(np.linalg.det(matrix)))
    surface = np.argwhere(mask & ~binary_erosion(mask)) @ matrix.T + affine[:3, 3]
    # Diameter of the largest 6-connected focus, measured between voxel centres.
    components, n = label(mask)
    diameter = None
    if n:
        largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
        points = np.argwhere(components == largest) @ matrix.T
        centred = points - points.mean(axis=0)
        rank = np.linalg.matrix_rank(centred)
        if rank >= 2:
            axes = np.linalg.svd(centred, full_matrices=False)[2][:rank]
            points = points[ConvexHull(centred @ axes.T).vertices]
        elif rank == 1:
            axis = np.argmax(np.ptp(points, axis=0))
            points = points[[points[:, axis].argmin(), points[:, axis].argmax()]]
        diameter = max(float(cdist(points[i:i+256], points).max()) for i in range(0, len(points), 256))
    return {"volume_ml": volume/1000, "diameter_mm": diameter, "foci": int(n)}, surface


def overlap(reference, prediction):
    a, b = int(reference.sum()), int(prediction.sum())
    tp = int(np.logical_and(reference, prediction).sum())
    components, n = label(reference)
    hits = int(np.count_nonzero(np.unique(components[prediction.astype(bool)])))
    return dict(dice=2*tp/(a+b) if a+b else None, recall=tp/a if a else None,
                precision=tp/b if b else None, missed=int(tp == 0) if a else None,
                focus_recall=hits/n if n else None, foci=n, detected=hits,
                reference_voxels=a, predicted_voxels=b,
                signed_relative_error=(b-a)/a if a else None)


def compare_masks(reference, prediction, reference_affine, prediction_affine):
    if reference.shape != prediction.shape or not np.allclose(reference_affine, prediction_affine,
                                                               rtol=0, atol=1e-5):
        raise ValueError("Masks must share a physical grid")
    ref, a = geometry(reference, reference_affine)
    pred, b = geometry(prediction, prediction_affine)
    error = abs(pred["volume_ml"] - ref["volume_ml"])
    hd, diameter = None, None
    if len(a) and len(b):
        hd = max(float(np.percentile(cKDTree(x).query(y)[0], 95)) for x, y in ((a, b), (b, a)))
        diameter = abs(ref["diameter_mm"] - pred["diameter_mm"])
    return {"reference": ref, "prediction": pred, "empty_prediction": not len(b),
            **overlap(reference, prediction),
            "signed_volume_error_ml": pred["volume_ml"] - ref["volume_ml"],
            "hd95_mm": hd, "diameter_error_mm": diameter, "volume_error_ml": error,
            "relative_volume_error": error/ref["volume_ml"] if len(a) else None}
