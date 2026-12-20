"""Run after core.py from the SGU project root."""
from pathlib import Path
import pandas as pd

root = Path("data/runs/stage_a/duke672_20261219")
base = root / "data/derived/duke"
ids = pd.read_csv(base / "server_v2/oof.csv", index_col=0).index
assert ids.is_unique and len(ids) == 645
out = pd.read_csv(base / "baseline/outcomes.csv", index_col=0).loc[ids]
age = pd.read_csv(base / "baseline/features.csv", index_col=0).loc[ids].age_mri_years
vol = np.log1p(pd.read_csv(root / "v2.csv", index_col=0).loc[ids].volume_mm3)
f = pd.read_excel("data/raw/duke/Imaging_Features.xlsx", index_col=0).loc[ids]
assert f.shape == (645, 529)
pub = np.log1p(pd.to_numeric(f.pop("Volume_cu_mm_Tumor"), errors="coerce"))
z = f.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
designs = {"automatic": np.c_[vol], "age_auto": np.c_[age, vol],
           "published": np.c_[pub], "both": np.c_[vol, pub],
           "panel": np.c_[age, vol, z]}
check("Duke_matched", out.time_days, out.event_type, designs, radiomics=True)
