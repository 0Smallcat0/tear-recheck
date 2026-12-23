#!/bin/bash
# setup.sh <task>: the lab's code at one fixed commit, its simulator versions, the released robomimic policy
set -e
sudo apt-get -qq update && sudo apt-get -qq install -y libegl1 libosmesa6 > /dev/null
pip install -q "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cpu
pip install -q numpy==1.26.4 robosuite==1.4.1 mujoco==3.6.0 "gymnasium<1" h5py scipy tqdm imageio imageio-ffmpeg matplotlib psutil termcolor
pip install -q --no-deps robomimic==0.3.0 tensorboardX protobuf packaging
git clone -q https://github.com/somsagar07/TAM.git /tmp/tam
git -C /tmp/tam checkout -q ${LAB:-d5bd21ffe753e8f2e7e1800f641426d3c552f6bb}
# policies: robomimic's own model zoo (MIT licence), copied to this repository's release because that server is slow
# demonstrations: robomimic's low_dim_v141.hdf5 from a Hugging Face copy with the same file size
for x in "$1.pth https://github.com/0Smallcat0/tear-recheck/releases/download/robomimic-policies/$1.pth" \
         "$1.hdf5 https://huggingface.co/datasets/theaiinstitute/q2rl_robomimic_datasets/resolve/main/$1/ph/low_dim_v141.hdf5"; do
  set -- "$1" $x; curl -sfL --retry 5 -o /tmp/$2 $3; set -- "$1"
done
sha256sum /tmp/$1.pth /tmp/$1.hdf5
python convert.py /tmp/$1.pth
