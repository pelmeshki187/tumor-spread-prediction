"""Accept the original frozen encoder only when the import path is the sole edit."""
import hashlib
from pathlib import Path


def matches_encoder(expected):
    source = Path(__file__).with_name("encoder3d.py").read_bytes()
    if hashlib.sha256(source).hexdigest() == expected:
        return True
    legacy = source.replace(b"from scripts.mri.mri_io import digest", b"from mri_io import digest", 1)
    return hashlib.sha256(legacy).hexdigest() == expected
