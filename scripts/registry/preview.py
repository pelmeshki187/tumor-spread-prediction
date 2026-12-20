"""Export a deidentified training example from the I-SPY 2 training split for the local viewer."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import SimpleITK as sitk


def export(development, output):
    dataset = development / "derived/nnUNet_raw/Dataset501_BreastDCE"
    train = json.loads((development / "splits/segmentation.json").read_text())["patients"]["train"]
    key = next(k for k in sorted(train) if k.startswith("ISPY2_") and
               (dataset / "labelsTr" / f"{k}.nii.gz").exists())
    paths = [dataset / "labelsTr" / f"{key}.nii.gz"] + [
        dataset / "imagesTr" / f"{key}_000{i}.nii.gz" for i in range(2)]
    images = [sitk.ReadImage(str(p)) for p in paths]
    for img in images[1:]:
        if img.GetSize() != images[0].GetSize() or not all(
            np.allclose(getattr(img, f)(), getattr(images[0], f)(), atol=1e-4)
            for f in ("GetSpacing", "GetOrigin", "GetDirection")
        ):
            raise ValueError("MRI grids differ")
    mask, *phases = [sitk.GetArrayFromImage(i) for i in images]
    if not mask.any() or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a non-empty binary mask")
    center = int(mask.sum(axis=(1, 2)).argmax())
    start, stop = max(0, center-12), min(len(mask), center+13)
    with zipfile.ZipFile(output, "x") as archive:
        archive.writestr("meta.json", json.dumps(dict(id=key, start=start, stop=stop, center=center,
                                                      spacing=images[0].GetSpacing())))
        for phase, volume in enumerate(phases):
            low, high = np.percentile(volume[start:stop], [1, 99.8])
            if not np.isfinite([low, high]).all() or high <= low:
                raise ValueError("Invalid image contrast")
            for z in range(start, stop):
                gray = np.clip((volume[z]-float(low))*255/(high-low), 0, 255).astype('uint8')
                for overlay in (0, 1):
                    rgb = np.repeat(gray[:, :, None], 3, axis=2)
                    if overlay:
                        region = mask[z] > 0
                        rgb[region] = .35*rgb[region] + .65*np.array([255, 104, 51])
                    buffer = io.BytesIO()
                    Image.fromarray(rgb).save(buffer, format="PNG")
                    archive.writestr(f"{phase}-{z}-{overlay}.png", buffer.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.development, args.output)
