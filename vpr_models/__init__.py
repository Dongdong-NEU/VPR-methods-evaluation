import torch

from vpr_models.resizing_wrapper import ResizingWrapper

try:
    from vpr_models import apgem, clique_mining, convap, mixvpr, netvlad, sfrs, boq, dinomix, supervlad, qaa
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        "\n\nIf you're getting this error it's almost certainly because you ran "
        "`git clone` without `--recursive`. You can either re-clone it or run "
        "`git submodule update --init --recursive`\n"
    )


def _build_eigenplaces_from_checkpoint(backbone, fc_output_dim, checkpoint_path, local_repo):
    """Build EigenPlaces model architecture without downloading any pretrained weights,
    then load the user-supplied checkpoint."""
    import sys, torchvision
    from torch import nn

    CHANNELS = {"ResNet18": 512, "ResNet50": 2048, "ResNet101": 2048, "ResNet152": 2048, "VGG16": 512}
    assert backbone in CHANNELS, f"backbone must be one of {list(CHANNELS.keys())}"

    if local_repo not in sys.path:
        sys.path.insert(0, local_repo)
    from eigenplaces_model.layers import Flatten, L2Norm, GeM

    if backbone.startswith("ResNet"):
        base = getattr(torchvision.models, backbone.lower())()
        layers = list(base.children())[:-2]
    elif backbone == "VGG16":
        base = torchvision.models.vgg16()
        layers = list(base.features.children())[:-2]
    backbone_net = nn.Sequential(*layers)

    aggregation = nn.Sequential(
        L2Norm(), GeM(), Flatten(),
        nn.Linear(CHANNELS[backbone], fc_output_dim),
        L2Norm(),
    )

    class _EigenPlacesModel(nn.Module):
        def __init__(self, bb, agg):
            super().__init__()
            self.backbone = bb
            self.aggregation = agg
        def forward(self, x):
            x = self.backbone(x)
            x = self.aggregation(x)
            return x

    model = _EigenPlacesModel(backbone_net, aggregation)

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_model(method, backbone=None, descriptors_dimension=None, checkpoint=None):
    if method == "sfrs":
        model = sfrs.SFRSModel()
    elif method == "apgem":
        model = apgem.GeM()
    elif method == "netvlad":
        model = netvlad.NetVLAD(descriptors_dimension=descriptors_dimension)
    elif method == "cosplace":
        model = torch.hub.load(
            "gmberton/cosplace", "get_trained_model", backbone=backbone, fc_output_dim=descriptors_dimension
        )
    elif method == "mixvpr":
        model = mixvpr.get_mixvpr(descriptors_dimension=descriptors_dimension)
    elif method == "convap":
        model = convap.get_convap(descriptors_dimension=descriptors_dimension)
    elif method == "eigenplaces":
        import os, sys
        local_repo = os.path.expanduser("~/.cache/torch/hub/gmberton_eigenplaces_main")
        if checkpoint:
            model = _build_eigenplaces_from_checkpoint(backbone, descriptors_dimension, checkpoint, local_repo)
        elif os.path.isdir(local_repo):
            model = torch.hub.load(
                local_repo, "get_trained_model", source="local", backbone=backbone, fc_output_dim=descriptors_dimension
            )
        else:
            model = torch.hub.load(
                "gmberton/eigenplaces", "get_trained_model", backbone=backbone, fc_output_dim=descriptors_dimension
            )
    elif method == "eigenplaces-indoor":
        model = torch.hub.load(
            "Enrico-Chiavassa/Indoor-VPR", "get_trained_model", backbone=backbone, fc_output_dim=descriptors_dimension
        )
    elif method.startswith("anyloc"):
        domain = method.split("-")[1]
        anyloc = torch.hub.load("AnyLoc/DINO", "get_vlad_model", backbone="DINOv2", domain=domain, device="cuda")
        model = ResizingWrapper(anyloc, resize_type="dino_v2_resize")
    elif method == "salad":
        salad = torch.hub.load("serizba/salad", "dinov2_salad")
        model = ResizingWrapper(salad, resize_type="dino_v2_resize")
    elif method == "clique-mining":
        clique_mining_model = clique_mining.get_clique_mining_model()
        model = ResizingWrapper(clique_mining_model, resize_type="dino_v2_resize")
    elif method == "salad-indoor":
        salad_indoor = torch.hub.load(
            "Enrico-Chiavassa/Indoor-VPR", "get_trained_model", method="salad", backbone="Dinov2", fc_output_dim=8448
        )
        model = ResizingWrapper(salad_indoor, resize_type="dino_v2_resize")
    elif method == "cricavpr":
        cricavpr = torch.hub.load("Lu-Feng/CricaVPR", "trained_model")
        model = ResizingWrapper(cricavpr, resize_type=224)
    elif method == "megaloc":
        model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")

    elif method == "boq":
        model = boq.get_boq(backbone=backbone, descriptors_dimension=descriptors_dimension)

    elif method == "dinomix":
        model = dinomix.get_dino_mix()

    elif method == "edtformer":
        import os, sys
        local_weight = "trained_models/edtformer/EDTformer.pth"
        hub_repo_dir = os.path.expanduser("~/.cache/torch/hub/Tong-Jin01_EDTformer_main")
        if os.path.exists(hub_repo_dir) and os.path.exists(local_weight):
            if hub_repo_dir not in sys.path:
                sys.path.insert(0, hub_repo_dir)
            from network import VPRNet
            model = VPRNet()
            model = torch.nn.DataParallel(model)
            ckpt = torch.load(local_weight, map_location="cpu", weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)
        else:
            model = torch.hub.load('Tong-Jin01/EDTformer', 'EDTformer')
        model = ResizingWrapper(model, resize_type="dino_v2_resize")

    elif method == "qaa":
        qaa_model = qaa.get_qaa(descriptors_dimension=descriptors_dimension)
        model = ResizingWrapper(qaa_model, resize_type="dino_v2_resize")

    elif method == "supervlad":
        model = supervlad.get_supervlad("SuperVLAD")
        model = ResizingWrapper(model, resize_type="dino_v2_resize")
    elif method == "supervlad-crossim":
        model = supervlad.get_supervlad("SuperVLAD-CrossImage")
        model = ResizingWrapper(model, resize_type="dino_v2_resize")
    
    return model
