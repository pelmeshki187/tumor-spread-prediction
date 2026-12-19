#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source ./env.sh
set -u
trap 'rc=$?; date; echo "$rc" > "$B/internal501.exit"; echo "exit $rc"' EXIT
date
exec 8>>"$A/gpu.lock"
flock 8
P="$D/derived/Dataset501_BreastDCE"
R="$D/runs/s2_hard"
T=nnUNetTrainerDCEHard
W="$nnUNet_results/Dataset501_BreastDCE/${T}__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_final.safetensors"
test "$(cat "$B/v2_chain.exit")" = 0
python - "$W" "$R" "$B" <<'PY'
import sys,json,torch
from pathlib import Path
from project_data import DATA,sha256
from run_experiment import read
from encoder3d import Crops,ResNet18
w,r,b=map(Path,sys.argv[1:])
v=r/'v2/last.pt'
s=DATA/'splits/segmentation.json'
p=read(s)['patients']
test=set(p['internal_test'])
assert len(test)==196 and not test.intersection(p['train']+p['val']+read(DATA/'manifests/pilot_ids.json'))
assert sha256(s)==read(r/'experiment.json')['split']
for name,file in [('segment',w),('ssl',v)]:
    result=read(next(r.glob(name+'-*.json')))
    assert result['success'] and result['checkpoint']==sha256(file)
state=torch.load(v,map_location='cpu',weights_only=True)
assert state['epoch']==100 and state['config']['spec']['segmenter_sha256']==sha256(w)
assert state['config']['split']==sha256(s)
net=ResNet18(state['config']['width'])
net.load_state_dict(state['model'])
net.eval()
torch.set_num_threads(2)
val=Crops(r/'roi','val')
with torch.inference_mode():
    x=torch.stack([val[i] for i in range(4)])
    z=net.encoder(x)
    assert torch.isfinite(z).all() and torch.equal(z,net.encoder(x)) and torch.linalg.matrix_rank(z-z.mean(0))>=2
with (b/'internal501.freeze.json').open('x') as f:
    json.dump(dict(segment=sha256(w),encoder=sha256(v),split=sha256(s),epoch=100,n=196),f)
print('Frozen models, validation repeatability and split checks passed')
PY
python scripts/prepare_mri.py "$D/manifests/all.csv" --mode internal_test
python scripts/nnunet_stage.py predict --shared-gpu --processes 1 --trainer "$T" --source "$P/internal_test" --output "$P/pred_internal_test"
python scripts/prepare_roi.py "$P/internal_test" "$P/pred_internal_test" "$P/roi_internal_test" "$W"
python scripts/segmentation_report.py --rois "$P/roi_internal_test/rois.json"
python - "$P" "$B" "$W" "$R" <<'PY'
import sys
from pathlib import Path
from run_experiment import read
from project_data import DATA,sha256,save_json
p,b,w,r=map(Path,sys.argv[1:])
f=read(b/'internal501.freeze.json')
assert sha256(w)==f['segment'] and sha256(r/'v2/last.pt')==f['encoder']
folder=p/'roi_internal_test'
rows=read(folder/'rois.json')['cases']
assert len(rows)==196 and {x['patient_key'] for x in rows}==set(read(DATA/'splits/segmentation.json')['patients']['internal_test'])
q=read(folder/'quality.json')['internal_test/all']
assert all(q[k]['n']==196 for k in ['dice','recall','volume_error_ml','missed'])
save_json(b/'internal501.summary.json',dict(frozen=f,quality=q))
print(q)
PY
