"""Lazy access to the frozen Duke export. No DICOM headers or filesystem URLs leave the server."""
from io import BytesIO
import json
from threading import RLock

import numpy as np
import pandas as pd

from scripts.project_data import sha256


def require(ok):
    if not ok:
        raise ValueError("Inconsistent Duke MRI export")


def geometry(mask, spacing):
    from skimage.measure import marching_cubes
    # Crop only empty margins. Padding closes any contact with the image edge.
    coords = np.nonzero(mask)
    require(len(coords[0]) > 0)
    box = tuple(slice(a.min(), a.max()+1) for a in coords)
    vertices, faces, normals, _ = marching_cubes(np.pad(mask[box], 1).astype('f'), .5, spacing=spacing)
    vertices -= (vertices.max(0)+vertices.min(0))/2
    # Interleaved position and normal in xyz, followed by indexed triangles.
    data = np.column_stack((vertices[:, ::-1], normals[:, ::-1])).astype('<f4')
    return len(data).to_bytes(4, 'little') + data.tobytes() + faces.astype('<u4').tobytes()


class Imaging:
    def __init__(self, path):
        self.root = path
        self.lock = RLock()
        self.current = self.phase = self.image = None
        self.mesh = {}

    def attach(self, db, folder):
        path = self.root
        index = path / 'duke/index.json'
        manifest = path / 'roi_duke/rois.json'
        roi = json.loads(manifest.read_text())
        meta = json.loads((path/'v2.provenance.json').read_text())
        report = json.loads((path/'reports/duke/server_v2.json').read_text())
        require(roi['mode'] == 'duke' and roi['index_sha256'] == sha256(index)
                and meta['input_sha256'] == sha256(manifest)
                and meta['csv_sha256'] == sha256(path/'v2.csv') == report['export_sha256'])
        for name in ['coverage.csv', 'oof.csv']:
            require(sha256(folder/'server_v2'/name) == sha256(path/'data/derived/duke/server_v2'/name))
        oof = pd.read_csv(folder/'server_v2/oof.csv', index_col='patient_id')
        volumes = pd.read_csv(path/'v2.csv', usecols=['patient_id', 'volume_mm3'], index_col='patient_id')
        require(volumes.index.is_unique and set(volumes.index) == set(oof.index))
        sources = {r['patient_key']: r for r in json.loads(index.read_text())['cases']}
        self.cases = {}
        ready = set()
        for row in roi['cases']:
            uid, key = row['source_id'], row['patient_key']
            source = sources[key]
            require(uid not in self.cases and source['source_id'] == uid
                    and row['study_uid'] == source['study_uid'] and row['role'] == 'duke')
            require(row.get('error') in (None, 'empty_prediction'))
            if not row.get('error'):
                require(np.isclose(row['volume_mm3'], volumes.at[uid, 'volume_mm3'], rtol=1e-8))
                ready.add(uid)
            self.cases[uid] = (key, row, source)
        require(ready == set(oof.index) and set(self.cases) <= {r[0] for r in db.execute('SELECT patient_id FROM duke')})
        db.execute('ALTER TABLE duke ADD COLUMN study TEXT')
        db.execute("UPDATE duke SET study='missing'")
        db.executemany("UPDATE duke SET study='empty' WHERE patient_id=?", [(i,) for i in self.cases])
        db.executemany("UPDATE duke SET study='ready',volume=? WHERE patient_id=?",
                       [(float(volumes.at[i, 'volume_mm3'])/1000, i) for i in ready])
        self.info = dict(pairs=len(self.cases), masks=len(ready))

    def load(self, uid):
        from scripts.mri.mri_io import binary, read_volume
        if self.current == uid:
            return
        key, row, _ = self.cases[uid]
        path = self.root/'pred_duke'/f'{key}.nii.gz'
        require(sha256(path) == row['mask_sha256'])
        ref, _ = read_volume(path)
        mask = binary(ref)
        spacing = ref.GetSpacing()
        require(mask.any() == ('error' not in row))
        require(np.isclose(mask.sum()*np.prod(spacing), row.get('volume_mm3', 0), rtol=1e-6))
        counts = mask.sum(axis=(1, 2))
        self.ref, self.mask = ref, mask
        self.info_current = dict(count=len(mask), center=int(counts.argmax()) if mask.any() else len(mask)//2,
                                 spacing=spacing, counts=counts.tolist())
        self.phase = self.image = None
        self.mesh = {}
        self.current = uid

    def get(self, uid, kind, phase=1, z=0, overlay=True):
        import SimpleITK as sitk
        from PIL import Image
        from scripts.mri.mri_io import read_volume, same_grid
        with self.lock:
            self.load(uid)
            if kind == 'study':
                return 'application/json', json.dumps(self.info_current).encode()
            if kind in ('mesh', 'largest'):
                if kind not in self.mesh:
                    volume = self.mask
                    if kind == 'largest':
                        from scipy.ndimage import label
                        labels, count = label(volume)
                        require(count > 0)
                        volume = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
                    self.mesh[kind] = geometry(volume, self.ref.GetSpacing()[::-1])
                return 'application/octet-stream', self.mesh[kind]
            require(kind == 'slice' and 0 <= z < len(self.mask) and phase in (0, 1))
            if self.phase != phase:
                key, _, source = self.cases[uid]
                path = self.root/'duke/images'/f'{key}_{phase:04d}.nii.gz'
                require(sha256(path) == source['sha256'][str(phase)])
                image, _ = read_volume(path)
                same_grid(self.ref, image)
                a = sitk.GetArrayViewFromImage(image)
                low, high = np.percentile(a[::3, ::3, ::3], [.5, 99.95])
                require(high > low)
                self.image, self.window, self.phase = image, (low, high), phase
            low, high = self.window
            gray = sitk.GetArrayViewFromImage(self.image)[z].astype(float)
            gray = np.clip((gray-low)*255/(high-low), 0, 255).astype('uint8')
            pixels = np.repeat(gray[:, :, None], 3, 2)
            if overlay and self.mask[z].any():
                from scipy.ndimage import binary_erosion
                region = self.mask[z]
                color = np.array([53, 235, 193])
                pixels[region] = .45*pixels[region] + .55*color
                pixels[region & ~binary_erosion(region)] = color
            buf = BytesIO()
            Image.fromarray(pixels).save(buf, format='PNG', compress_level=2)
            return 'image/png', buf.getvalue()
