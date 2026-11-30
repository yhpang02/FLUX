"""Assign five deterministic geometric trajectory modes."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from CrowdSim.flux.models.trajectory_modes_k5 import MODE_COUNT, MODE_NAMES, MODE_SCHEMA, trajectory_cluster_features
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset
from CrowdSim.navdp.train_navdp import split_episode_indices

DETOUR_AMPLITUDE_M = 0.45
ENDPOINT_BEARING_RAD = np.deg2rad(18.0)
NET_TURN_RAD = np.deg2rad(20.0)
TURN_REVERSAL_RAD = np.deg2rad(12.0)

def semantic_trajectory_labels(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actions=np.asarray(actions,dtype=np.float32)
    if actions.ndim != 3 or actions.shape[1:] != (24,3):
        raise ValueError(f"camera_local_actions must be [N,24,3], got {actions.shape}")
    delta=actions/ACTION_SCALE; xy=np.cumsum(delta[...,:2],axis=1); yaw=np.cumsum(delta[...,2],axis=1)
    endpoint=xy[:,-1]; bearing=np.arctan2(endpoint[:,1],np.maximum(endpoint[:,0],1e-6)); net=yaw[:,-1]
    effort=np.abs(delta[...,2]).sum(1); reversal=effort-np.abs(net)
    progress=np.arange(1,25,dtype=np.float32)/24.0
    residual=xy-progress[None,:,None]*endpoint[:,None,:]
    direction=endpoint/np.maximum(np.linalg.norm(endpoint,axis=1,keepdims=True),1e-6)
    normal=np.stack((-direction[:,1],direction[:,0]),axis=1)
    lateral=(residual*normal[:,None,:]).sum(-1)
    peak=np.abs(lateral).argmax(1); rows=np.arange(len(actions)); amplitude=np.abs(lateral[rows,peak]); side=lateral[rows,peak]
    labels=np.zeros(len(actions),dtype=np.int64)
    detour=(amplitude>=DETOUR_AMPLITUDE_M)&(np.abs(bearing)<ENDPOINT_BEARING_RAD)&((np.abs(net)<NET_TURN_RAD)|(reversal>TURN_REVERSAL_RAD))
    labels[detour&(side>0)]=3; labels[detour&(side<=0)]=4
    turn=(~detour)&((np.abs(net)>NET_TURN_RAD)|(np.abs(bearing)>ENDPOINT_BEARING_RAD)); score=.7*net+.3*bearing
    labels[turn&(score>0)]=1; labels[turn&(score<=0)]=2
    return labels,xy

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',required=True); ap.add_argument('--output'); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--validation-ratio',type=float,default=.1); args=ap.parse_args()
    path=Path(args.dataset).expanduser().resolve(); output=Path(args.output).expanduser().resolve() if args.output else path/'trajectory_k5.pt'; ds=NavDPDataset(path)
    train,val=split_episode_indices(ds.sample_index,args.validation_ratio,args.seed); train_mask=np.zeros(len(ds),bool); train_mask[train]=True
    labels,trajectories=semantic_trajectory_labels(np.asarray(ds.camera_local_actions)); features=trajectory_cluster_features(torch.from_numpy(trajectories)).numpy().astype(np.float32)
    mean=features[train_mask].mean(0); std=np.maximum(features[train_mask].std(0),1e-6); normalized=(features-mean)/std
    centers=np.stack([trajectories[train_mask&(labels==m)].mean(0) for m in range(MODE_COUNT)]).astype(np.float32)
    normalized_centers=np.stack([normalized[train_mask&(labels==m)].mean(0) for m in range(MODE_COUNT)]).astype(np.float32)
    payload={'cluster_id':torch.from_numpy(labels),'cluster_centers_trajectory':torch.from_numpy(centers),'cluster_centers_normalized':torch.from_numpy(normalized_centers),'feature_mean':torch.from_numpy(mean),'feature_std':torch.from_numpy(std),'train_mask':torch.from_numpy(train_mask),'terminal_mask':ds.terminal_mask.clone(),'metadata':{'schema':MODE_SCHEMA,'mode_names':MODE_NAMES,'num_clusters':MODE_COUNT,'assignment':'deterministic_geometry','dataset':str(path),'samples':len(ds),'seed':args.seed,'validation_ratio':args.validation_ratio,'thresholds':{'detour_amplitude_m':DETOUR_AMPLITUDE_M,'endpoint_bearing_degrees':18.0,'net_turn_degrees':20.0,'turn_reversal_degrees':12.0}}}
    output.parent.mkdir(parents=True,exist_ok=True); torch.save(payload,output); print(f"saved {output} samples={len(ds):,} counts={torch.bincount(payload['cluster_id'],minlength=MODE_COUNT).tolist()}")
if __name__=='__main__': main()
