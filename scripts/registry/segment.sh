#!/bin/bash
set -eo pipefail
umask 077
# The parent process holds the shared GPU lock throughout inference.
source "$1/b501/env.sh"
cd "$A/fit501"
python -c 'import torch,sys; f,t=torch.cuda.mem_get_info(); sys.exit(0 if f > .9*t else 75)'
export nnUNet_extTrainer="$PWD/scripts/trainers"
exec python scripts/nnunet_device.py predict -i "$2/duke/images" -o "$2/pred_duke" \
    -d 501 -c 3d_fullres -f 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerDCEHard \
    -chk checkpoint_final.safetensors -npp 1 -nps 1
