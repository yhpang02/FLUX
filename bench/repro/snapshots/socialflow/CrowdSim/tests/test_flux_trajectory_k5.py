import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace
from CrowdSim.flux.models.semantic_mode_conditioning import rgbd_tail_modules
from CrowdSim.flux.models.semantic_mode_conditioning import mode_balanced_sample_weights
from CrowdSim.flux.models.trajectory_modes_k5 import MODE_COUNT, MODE_NAMES, MODE_SCHEMA
from CrowdSim.flux.train_flux_k5 import sqrt_inverse_sample_weights
from CrowdSim.tools.fit_trajectory_k5 import semantic_trajectory_labels

def actions_from_xy(xy):
    xy=np.asarray(xy,np.float32); delta=np.diff(np.concatenate([np.zeros((1,2),np.float32),xy],0),axis=0)
    yaw=np.unwrap(np.arctan2(delta[:,1],delta[:,0])); dyaw=np.diff(np.concatenate([[0.],yaw])).astype(np.float32)
    return np.concatenate([delta,dyaw[:,None]],1)*4.0

def test_semantic5_schema():
    assert MODE_COUNT==5
    assert MODE_NAMES == ('straight','left_turn','right_turn','left_detour','right_detour')
    assert MODE_SCHEMA=='trajectory_semantic5_geometry_v1'

def test_semantic_geometry_labels_straight_turn_and_detour():
    t=np.linspace(1/24,1,24,dtype=np.float32)
    straight=np.stack([4*t,np.zeros_like(t)],1)
    left_turn=np.stack([3*np.sin(.7*t),3*(1-np.cos(.7*t))],1)
    right_turn=left_turn*np.array([1,-1],np.float32)
    left_detour=np.stack([4*t,.7*np.sin(np.pi*t)],1)
    right_detour=left_detour*np.array([1,-1],np.float32)
    labels,_=semantic_trajectory_labels(np.stack([actions_from_xy(x) for x in [straight,left_turn,right_turn,left_detour,right_detour]]))
    assert labels.tolist()==[0,1,2,3,4]

def test_sqrt_inverse_sampler_is_moderate_not_uniform():
    modes=torch.tensor([0]*64+[1]*16+[2]*16+[3]*2+[4]*2)
    weights,counts=sqrt_inverse_sample_weights(modes)
    expected=torch.sqrt(counts.float()); expected/=expected.sum()
    mass=torch.stack([weights[modes==i].sum() for i in range(5)]).float(); mass/=mass.sum()
    torch.testing.assert_close(mass,expected)
    assert mass[0] > mass[3]
    assert mass[3] > torch.tensor(0.02)

def test_generator_weights_strictly_balance_five_modes():
    modes=torch.tensor([0]*64+[1]*16+[2]*16+[3]*2+[4]*2)
    weights,counts=mode_balanced_sample_weights(modes,list(range(len(modes))))
    mass=torch.stack([weights[modes==i].sum() for i in range(5)])
    torch.testing.assert_close(mass,mass[:1].expand_as(mass))
    assert counts.tolist()==[64,16,16,2,2]

def test_rgbd_tail_reenables_gradient_inside_frozen_encoder():
    class FrozenEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerDecoderLayer(4, 1, batch_first=True)
            self.former_net = nn.TransformerDecoder(layer, 2)
            self.project_layer = nn.Linear(4, 4)
        def forward(self, query, memory):
            with torch.no_grad():
                return self.project_layer(self.former_net(query, memory))
    encoder = FrozenEncoder()
    model = SimpleNamespace(rgbd_encoder=encoder)
    encoder.requires_grad_(False)
    tail = rgbd_tail_modules(model)
    for module in tail:
        module.requires_grad_(True); module.train()
    output = encoder(torch.randn(2, 3, 4), torch.randn(2, 5, 4))
    output.square().mean().backward()
    assert all(p.grad is not None for module in tail for p in module.parameters())
    assert all(p.grad is None for p in encoder.former_net.layers[0].parameters())
