#!/usr/bin/env bash
# Run from b501 next to the pinned server env.sh. Keep fit501 unchanged.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>>v2_chain.lock
flock -n 9 || exit 73
job=$PWD
trap 'rc=$?; echo "$rc" > "$job/v2_chain.exit"; date; echo "exit $rc"' EXIT
source ./env.sh
set -u
echo "$$" > "$job/v2_chain.pid"
date
echo "Waiting for S2 Hard validation and release of train.lock"
flock -s "$B/train.lock" true
exec 8>>"$A/gpu.lock"
flock 8
date
echo "Checking segment result (queue exit alone is not authoritative)"
python - <<'PY'
import os, math, time, subprocess, json, shutil
from pathlib import Path
from collections import Counter
import torch
from project_data import DATA,sha256
from run_experiment import read
from nnunet_stage import final_weights
from encoder3d import Crops
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)
root=DATA/'runs/s2_hard'
cfgpath='configs/segmentation/s2_hard.json'
cfg=dict(read(Path(cfgpath)),shared_gpu=True)
require(cfg==read(root/'experiment.json')['config'] and cfg['ssl']['epochs']==100,'Config mismatch')
weights=final_weights(cfg['id'],cfg['preset'],cfg['trainer'])
def result(action):
    files=sorted(root.glob(action+'-*.json'))
    require(files, 'Missing report: '+action)
    r=read(files[-1])
    require(r['success'] and r['action']==action, action+' did not succeed')
    return r
def validation(r):
    v=r['validation']
    require(v['n']==98 and all(v[k]['n']==98 and math.isfinite(v[k]['mean'])
        for k in ('dice','recall','volume_error_ml','false_foci_ml')), 'Incomplete validation')
    require(v['dice']['mean']>0 and v['recall']['mean']>0, 'No overlap')
    print('Validation',v['dice'],v['recall'], 'failed',v['failed'])
seg=result('segment')
require(seg['checkpoint']==sha256(weights),'Final checkpoint mismatch')
validation(seg)
require(not any((root/k).exists() for k in ('pred','roi','v2')), 'Existing output, inspect before retry')
require(shutil.disk_usage(root).free>20*2**30,'Insufficient disk space')
def launch(action):
    while torch.cuda.mem_get_info()[0]<6*2**30:
        print('Waiting for GPU memory')
        time.sleep(60)
    print(time.ctime(),action)
    return subprocess.Popen(['python','scripts/run_experiment.py','--config',cfgpath,
        '--shared-gpu','--action',action,'--execute'])
require(launch('score').wait()==0,'Prediction or crop preparation failed')
validation(result('score'))
roi=root/'roi'
rows=read(roi/'rois.json')['cases']
require(Counter(r['role'] for r in rows)=={'train':686,'val':98},'Unexpected split')
expected=read(Path(os.environ['nnUNet_raw'])/'Dataset501_BreastDCE/index.json')['cases']
require({(r['patient_key'],r['role']) for r in rows}=={(r['patient_key'],r['role']) for r in expected},'ROI role mismatch')
require(all('metrics' in r for r in rows),'Missing mask metrics')
for role,n in [('train',686),('val',98)]:
    data=Crops(roi,role)
    print(role,'usable',len(data),'of',n)
    require(len(data)>=.9*n,'More than 10% unusable crops; inspect before SSL')
    for x in data:
        require(x.shape==(2,64,64,64),'Unexpected ROI')
out=root/'v2'
proc=launch('ssl')
def snapshot():
    if not (out/'metrics.json').exists(): return
    try:
        epoch=len(read(out/'metrics.json'))
    except json.JSONDecodeError:
        return
    if epoch not in (25,50,75): return
    dst=out/f'epoch_{epoch}.pt'
    if dst.exists(): return
    os.link(out/'last.pt',dst)
    actual=torch.load(dst,map_location='cpu',weights_only=True)['epoch']
    if actual!=epoch:
        dst.rename(out/f'observed_{actual}.pt')
    print('Archived epoch',actual)
while proc.poll() is None:
    try:
        snapshot()
    except Exception as e:
        print('Snapshot warning',e)
    time.sleep(3)
require(proc.returncode==0,'SSL failed')
require(result('ssl')['checkpoint']==sha256(out/'last.pt'),'SSL checkpoint mismatch')
history=read(out/'metrics.json')
require(len(history)==100 and all(math.isfinite(m[k]) for m in history for k in ('loss','val_std','effective_rank')),'Invalid history')
for i in [1,25,50,75,100]: print(i,history[i-1])
require(history[-1]['val_std']>0 and history[-1]['effective_rank']>1,'Collapsed features')
print('V2 finished. Review validation before opening held-out data.')
PY
