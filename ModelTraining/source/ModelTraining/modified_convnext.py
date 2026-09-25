import torch
import torch.nn as nn
import torchvision.models as models


# ----------------------------------------------------------------------------
# New module: channels-first LayerNorm, to insert before the depthwise conv
# ----------------------------------------------------------------------------
class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dim of an NCHW tensor."""

    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.ln(x)
        return x.permute(0, 3, 1, 2)  # NHWC -> NCHW


# ----------------------------------------------------------------------------
# Generic setattr-based surgery helpers
# ----------------------------------------------------------------------------
def get_parent_and_leaf(model, dotted_name):
    """'features.1.0.block.0' -> (parent_module, '0')"""
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent, parts[-1]


def _set_child(parent, leaf, new_module):
    if leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def insert_before(model, target_name, new_module):
    """Make new_module run right before the module at target_name."""
    parent, leaf = get_parent_and_leaf(model, target_name)
    original = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
    _set_child(parent, leaf, nn.Sequential(new_module, original))


def delete_module(model, target_name):
    """Replace the module at target_name with a no-op (nn.Identity)."""
    parent, leaf = get_parent_and_leaf(model, target_name)
    _set_child(parent, leaf, nn.Identity())


# ----------------------------------------------------------------------------
# ConvNeXt-specific predicates
#
# Each CNBlock.block is:
#   (0) Conv2d(dim, dim, groups=dim)   <- insert LayerNorm2d before this
#   (1) Permute NCHW -> NHWC
#   (2) LayerNorm(dim)                 <- delete this (replaced by Identity;
#                                          the Permute at (1) already handles
#                                          the layout change, so no second
#                                          permute is needed)
#   (3) Linear(dim, 4*dim)
#   (4) GELU
#   (5) Linear(4*dim, dim)
#   (6) Permute NHWC -> NCHW
# ----------------------------------------------------------------------------
def is_target_conv(name, module):
    return name.endswith(".block.0") and isinstance(module, nn.Conv2d)


def is_target_ln(name, module):
    return name.endswith(".block.2") and isinstance(module, nn.LayerNorm)


def modify_convnext(model):
    # snapshot both target sets BEFORE mutating anything, since named_modules()
    # is a generator over the live model and mutating mid-iteration is unsafe
    conv_targets = [(n, m) for n, m in model.named_modules() if is_target_conv(n, m)]
    ln_targets = [(n, m) for n, m in model.named_modules() if is_target_ln(n, m)]

    for name, conv in conv_targets:
        insert_before(model, name, LayerNorm2d(conv.in_channels))

    for name, _ in ln_targets:
        delete_module(model, name)

    return model


# ----------------------------------------------------------------------------
# Usage
# ----------------------------------------------------------------------------
def get_modified_convnext_tiny():
    # architecture only, no pretrained weights
    model = models.convnext_tiny(weights=None)
    model = modify_convnext(model)
    return model
