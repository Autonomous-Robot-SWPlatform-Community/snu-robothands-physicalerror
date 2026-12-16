"""Isolated ETRI ACT/DETR architecture; dependencies are imported on demand."""

from types import SimpleNamespace


def build_model(config):
    from .detr_vae import build

    args = SimpleNamespace(
        lr_backbone=1e-5, backbone='resnet18', masks=False, dilation=False,
        position_embedding='sine', dropout=0.1, pre_norm=False,
        camera_names=list(config['camera_names']),
        hidden_dim=config['hidden_dim'], dim_feedforward=config['dim_feedforward'],
        enc_layers=config['enc_layers'], dec_layers=config['dec_layers'],
        nheads=config['nheads'], num_queries=config['num_queries'],
        action_dim=config['action_dim'], no_encoder=False,
        vq=False, vq_class=None, vq_dim=None)
    return build(args)
