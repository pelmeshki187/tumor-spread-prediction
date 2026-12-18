"""Single-volume readers. DICOM directories must contain one classic MR series."""
import hashlib
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dicom_headers(directory):
    """Validate a classic MR series and return slices in physical order."""
    tags = ["Modality", "NumberOfFrames", "SeriesInstanceUID", "StudyInstanceUID",
            "PatientID", "Rows", "Columns", "SOPInstanceUID", "ImageOrientationPatient",
            "PixelSpacing", "ImagePositionPatient"]
    items = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        d = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        if d.Modality != "MR" or int(getattr(d, "NumberOfFrames", 1)) != 1:
            raise ValueError("Only classic single-frame MR slices supported")
        items.append((path, d))
    if len(items) < 2:
        raise ValueError("Too few slices")
    ref = items[0][1]
    for key in ("SeriesInstanceUID", "StudyInstanceUID", "PatientID", "Rows", "Columns"):
        if any(getattr(d, key) != getattr(ref, key) for _, d in items):
            raise ValueError(f"Mixed DICOM {key}")
    if len({d.SOPInstanceUID for _, d in items}) != len(items):
        raise ValueError("Repeated SOPInstanceUID")
    axes = np.array(ref.ImageOrientationPatient, float).reshape(2, 3)
    if not np.all(np.asarray(ref.PixelSpacing, float) > 0):
        raise ValueError("Invalid pixel spacing")
    if not np.allclose(axes @ axes.T, np.eye(2), atol=1e-4):
        raise ValueError("Non-orthogonal orientation")
    for _, d in items:
        if not np.allclose(d.ImageOrientationPatient, axes.ravel(), atol=1e-5) or not np.allclose(
                d.PixelSpacing, ref.PixelSpacing, atol=1e-5):
            raise ValueError("Inconsistent DICOM geometry")
    normal = np.cross(*axes)
    coords = np.array([d.ImagePositionPatient for _, d in items], float)
    order = np.argsort(coords @ normal)
    delta = np.diff(coords[order], axis=0)
    step = np.median(delta @ normal)
    if step <= 0 or not np.allclose(delta, normal * step, atol=0.01, rtol=0.001):
        raise ValueError("Duplicate, irregular, missing or tilted slices")
    return [items[i] for i in order]


def dicom_series(directory):
    items = dicom_headers(directory)
    ref = items[0][1]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(path) for path, _ in items])
    return reader.Execute(), (str(ref.StudyInstanceUID), str(ref.SeriesInstanceUID), str(ref.PatientID))


def read_volume(path):
    if path.is_dir():
        image, ids = dicom_series(path)
    elif path.name.lower().endswith((".nii", ".nii.gz")):
        image, ids = sitk.ReadImage(str(path)), None
    else:
        raise ValueError("Expected NIfTI or single-series DICOM directory")
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected one scalar 3D image")
    if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError("Nonfinite voxels")
    affine(image)
    return image, ids


def affine(image):
    # SimpleITK index order is xyz, numpy arrays are zyx.
    basis = np.array(image.GetDirection()).reshape(3, 3)
    matrix = np.eye(4)
    matrix[:3, :3] = (basis @ np.diag(image.GetSpacing()))[:, ::-1]
    matrix[:3, 3] = image.GetOrigin()
    if not np.isfinite(matrix).all() or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-4):
        raise ValueError("Unsupported affine")
    return matrix


def same_grid(reference, image):
    if reference.GetSize() != image.GetSize() or not np.allclose(
            affine(reference), affine(image), rtol=0, atol=1e-4):
        raise ValueError("Grid mismatch. Review registration before conversion")


def binary(image):
    arr = sitk.GetArrayFromImage(image)
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("Expected binary mask")
    return arr.astype(bool)


def preview(image, mask, path):
    arr = sitk.GetArrayViewFromImage(image)
    center = np.array(arr.shape)//2
    if mask is not None and mask.any():
        points = np.argwhere(mask)
        center = points[len(points)//2]
    canvas = Image.new("RGB", (768, 256))
    for k, i in enumerate(center):
        plane = np.take(arr, i, axis=k).astype(float)
        lo, hi = np.percentile(plane, [1, 99.5])
        gray = np.uint8(255*np.clip((plane-lo)/max(hi-lo, 1e-8), 0, 1))
        rgb = np.repeat(gray[..., None], 3, axis=2)
        if mask is not None:
            rgb[np.take(mask, i, axis=k), 0] = 255
        h, w = np.array(plane.shape)*np.delete(image.GetSpacing()[::-1], k)
        scale = 256/max(h, w)
        tile = Image.fromarray(rgb).resize((max(1, round(w*scale)), max(1, round(h*scale))))
        canvas.paste(tile, (256*k+(256-tile.width)//2, (256-tile.height)//2))
    canvas.save(path)
