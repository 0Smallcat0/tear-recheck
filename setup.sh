#!/bin/bash
# setup.sh <task>: the lab's code at one fixed commit, its simulator versions, the released robomimic policy
set -e
pip install -q "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cpu
pip install -q numpy==1.26.4 robosuite==1.4.1 mujoco==3.6.0 "gymnasium<1" h5py scipy tqdm imageio imageio-ffmpeg matplotlib psutil termcolor
pip install -q --no-deps robomimic==0.3.0 tensorboardX protobuf packaging
git clone -q https://github.com/somsagar07/TAM.git /tmp/tam
git -C /tmp/tam checkout -q ${LAB:-d5bd21ffe753e8f2e7e1800f641426d3c552f6bb}
Z=http://downloads.cs.stanford.edu/downloads/rt_benchmark
case $1 in lift) F=lift_ph_low_dim_epoch_1000_succ_100;; can) F=can_ph_low_dim_epoch_1150_succ_100;; square) F=square_ph_low_dim_epoch_1850_succ_84;; esac
curl -sfL --retry 5 -o /tmp/$1.pth $Z/model_zoo/$1/bc_rnn/$F.pth
curl -sfL --retry 5 -o /tmp/$1.hdf5 $Z/$1/ph/low_dim_v141.hdf5
sha256sum /tmp/$1.pth /tmp/$1.hdf5
