"""The CosmoMap network: a 3D U-Net with FiLM conditioning.

Three levels of 64, 128 and 256 channels, one residual block per level and two
convolutions in the bottleneck, group normalisation and spatial dropout; 11,056,772
parameters with the default config. With ``heteroscedastic=True`` the output has a mean
and a log-variance channel per field.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from cosmomap.config import Config
from cosmomap.models.blocks import conditioning_network, res_block_3d


def build_model(config: Config) -> keras.Model:
    mc, p = config.model, config.data.patch_size
    if p % 2**mc.depth:
        raise ValueError(f"patch_size ({p}) must be divisible by 2**depth ({2**mc.depth})")
    filters = [mc.base_filters * 2**i for i in range(mc.depth)]

    image = keras.Input(shape=(p, p, p, config.n_in), name="image")
    cosmo = keras.Input(shape=(config.n_cond,), name="cosmo")
    cond = conditioning_network(cosmo, mc.cond_hidden)

    x = layers.Conv3D(mc.base_filters, 3, padding="same", name="stem_conv")(image)
    x = layers.GroupNormalization(groups=min(mc.groups, mc.base_filters), name="stem_gn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    skips = []
    for i, f in enumerate(filters):
        x = res_block_3d(x, cond, f, mc.groups, mc.dropout, name=f"enc{i}", convs=mc.convs_per_block)
        skips.append(x)
        x = layers.MaxPooling3D(2, name=f"enc{i}_pool")(x)
    x = res_block_3d(x, cond, filters[-1], mc.groups, mc.dropout, name="bottleneck", convs=mc.bottleneck_convs)
    for i, f in enumerate(reversed(filters)):
        x = layers.Conv3DTranspose(f, 2, strides=2, padding="same", name=f"dec{i}_up")(x)
        x = layers.Concatenate(name=f"dec{i}_concat")([x, skips.pop()])
        x = res_block_3d(x, cond, f, mc.groups, mc.dropout, name=f"dec{i}", convs=mc.convs_per_block)
    # float32 output layer under mixed precision
    out = layers.Conv3D(config.out_channels, 1, padding="same", name="prediction", dtype="float32")(x)
    return keras.Model(inputs={"image": image, "cosmo": cosmo}, outputs=out, name="cosmomap_unet")
