#! /bin/bash

# source ~/hailing.env

# Configure input data 
filePrefix="/lustre/collider/mocen/project/trident-fast-recon/workspace_after_20250719_first_photon_hit/data/merge-muon-01-100tev/"
fileList=( "${filePrefix}/" )
# fileList=( "${filePrefix}signal_16Jan2023/xyz_domGT20/" )

nChannels=2
nClasses=3

data_size=100000
num_epochs=100
num_slices_train=2
num_slices_test=1
num_slices_apply=1
lr=0.0004
batch_size=512
#batch_size=1
# Apply only
apply_only=0
apply_only=1

# Pre-train
pre_train=0
pre_train=1
pre_net="./net.pt"
pre_log="./train-result.json"

# torchrun --nproc_per_node=$nGPU --master_port 25001 cnn/main.py --fileList ${fileList[@]} \
#                 --data_size $data_size --num_slices_train $num_slices_train --num_slices_test $num_slices_test \
#                 --num_slices_apply $num_slices_apply --num_classes $nClasses --num_channels $nChannels \
#                 --apply_only $apply_only  --pre_train $pre_train  --pre_net $pre_net  --pre_log $pre_log --num_epochs=$num_epochs

python gnn/main.py --fileList "${fileList[@]}" \
                --data_size $data_size --num_slices_train $num_slices_train --num_slices_test $num_slices_test \
                --num_slices_apply $num_slices_apply --num_classes $nClasses --num_channels $nChannels \
                --apply_only $apply_only  --pre_train $pre_train  --pre_net $pre_net  --pre_log $pre_log --num_epochs=$num_epochs \
                --lr $lr --batch_size $batch_size
