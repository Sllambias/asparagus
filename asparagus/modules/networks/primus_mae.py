import re
import torch
import torch.nn as nn
from asparagus.functional.tokens import spatial_to_tokens
from asparagus.modules.networks.components.eva import Eva
from einops import rearrange
from gardening_tools.modules.networks.BaseNet import BaseNet
from gardening_tools.modules.networks.components.transformer import PatchEmbed
from gardening_tools.modules.networks.components.weight_init import InitWeights_He
from lightning.pytorch.utilities import rank_zero_info
from timm.layers import RotaryEmbeddingCat, trunc_normal_
from typing import Tuple


class PrimusMAE(BaseNet):
    def __init__(
        self,
        input_channels: int,
        embed_dim: int,
        patch_embed_size: Tuple[int, ...],
        num_classes: int,
        eva_depth: int = 24,
        eva_numheads: int = 16,
        input_shape: Tuple[int, ...] = None,
        num_register_tokens: int = 0,
        use_rot_pos_emb: bool = True,
        use_abs_pos_embed: bool = True,
        mlp_ratio=4 * 2 / 3,
        drop_path_rate=0,
        patch_drop_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        rope_impl=RotaryEmbeddingCat,
        rope_kwargs=None,
        init_values=None,
        scale_attn_inner=False,
        decoder_eva_depth: int = 2,
        decoder_eva_num_heads: int = 12,
        decoder_eva_embed_dim: int = 792,
        norm_pix_loss: bool = False,
    ):
        """
        Architecture as proposed in the Primus paper (https://arxiv.org/pdf/2503.01835)
        `Primus: Enforcing Attention Usage for 3D Medical Image Segmentation`
        consists of simple patch_embedding, a EVA ViT encoder with a few adaptations.
        """
        assert input_shape is not None
        assert len(input_shape) == 3, "Currently only 3d is supported"
        assert all([j % i == 0 for i, j in zip(patch_embed_size, input_shape)])
        assert num_register_tokens == 0, "Register tokens > 0 is not currently supported in PrimusMAE."

        super().__init__()

        # PrimusMAE handles masking internally via patch_drop_rate;
        # used by transforms to turn Torch_Mask off
        self.model_will_mask = patch_drop_rate > 0.0
        self.patch_level_loss = True
        self.patch_embed_size = patch_embed_size
        self.norm_pix_loss = norm_pix_loss

        self.embed = PatchEmbed(patch_embed_size, input_channels, embed_dim)
        self.embed.apply(InitWeights_He(1e-2))
        self.stem_weight_name = "embed.proj.weight"  # used during weight loading of pt for ft

        # ViT Encoder with EVA blocks
        # Handles patch dropping and restoration internally
        self.encoder_eva = Eva(
            embed_dim=embed_dim,
            depth=eva_depth,
            num_heads=eva_numheads,
            ref_feat_shape=tuple([i // ds for i, ds in zip(input_shape, patch_embed_size)]),
            num_reg_tokens=num_register_tokens,
            use_rot_pos_emb=use_rot_pos_emb,
            use_abs_pos_emb=use_abs_pos_embed,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            patch_drop_rate=patch_drop_rate,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            rope_impl=rope_impl,
            rope_kwargs=rope_kwargs,
            init_values=init_values,
            scale_attn_inner=scale_attn_inner,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_eva_embed_dim))
        trunc_normal_(self.mask_token, std=0.02)

        rank_zero_info("Using MAE-style decoder with EVA blocks. If you are not pretraining, this is probably wrong!")

        self.decoder_embed = nn.Linear(embed_dim, decoder_eva_embed_dim, bias=True)
        nn.init.xavier_uniform_(self.decoder_embed.weight)
        nn.init.constant_(self.decoder_embed.bias, 0)

        self.decoder_eva = Eva(
            embed_dim=decoder_eva_embed_dim,
            depth=decoder_eva_depth,
            num_heads=decoder_eva_num_heads if decoder_eva_num_heads is not None else eva_numheads,
            ref_feat_shape=tuple([i // ds for i, ds in zip(input_shape, patch_embed_size)]),
            num_reg_tokens=0,
            use_rot_pos_emb=use_rot_pos_emb,
            use_abs_pos_emb=use_abs_pos_embed,
            mlp_ratio=mlp_ratio,
            drop_path_rate=0.0,
            patch_drop_rate=0.0,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            rope_impl=rope_impl,
            rope_kwargs=rope_kwargs,
            init_values=init_values,
            scale_attn_inner=scale_attn_inner,
        )

        rank_zero_info("Using patch-level loss.")
        self.head = nn.Sequential(
            nn.LayerNorm(decoder_eva_embed_dim),
            nn.Linear(
                decoder_eva_embed_dim,
                patch_embed_size[0] * patch_embed_size[1] * patch_embed_size[2] * num_classes,
            ),
        )
        # Folllowing https://github.com/facebookresearch/mae/blob/main/models_mae.py
        # which follows JAX
        nn.init.constant_(self.head[0].bias, 0)
        nn.init.constant_(self.head[0].weight, 1.0)
        nn.init.xavier_uniform_(self.head[1].weight)
        nn.init.constant_(self.head[1].bias, 0)

        self.num_classes = num_classes

    def forward(self, x, ret_mask=False):
        if ret_mask:
            dec_out, _, full_mask = self.forward_with_features(x, ret_mask=ret_mask)
            return dec_out, full_mask
        else:
            dec_out, _, _ = self.forward_with_features(x, ret_mask=ret_mask)
            return dec_out

    def forward_with_features(self, x, ret_mask=False):
        FW, FH, FD = x.shape[2:]
        x = self.embed(x)
        W, H, D = x.shape[2:]
        num_patches = W * H * D

        # Flatten tokens to shape (B, (H*W*D), C) for transformer
        x = spatial_to_tokens(x)

        # Encode with EVA, which handles patch dropping
        encoder_features, keep_indices = self.encode(x)

        # Decode
        features = self.decoder_embed(encoder_features)
        features, restoration_mask = self.restore_full_sequence(features, keep_indices, num_patches)
        features, _ = self.decoder_eva(features)

        dec_out = self.head(features)

        # (B, C, N_kept) of the kept tokens, channel-first like the other networks' features
        return dec_out, encoder_features.transpose(1, 2).detach(), restoration_mask

    def encode(self, x):
        return self.encoder_eva(x)

    def restore_mask(self, restoration_mask, input_shape):
        """Token mask to an input-sized (B, 1, FW, FH, FD) mask, 1 for kept and 0 for masked voxels."""
        FW, FH, FD = input_shape
        pW, pH, pD = self.patch_embed_size
        W, H, D = FW // pW, FH // pH, FD // pD
        mask = rearrange(restoration_mask, "b (h w d) -> b w h d", h=H, w=W, d=D)
        full_mask = mask.repeat_interleave(FW // W, dim=1).repeat_interleave(FH // H, dim=2).repeat_interleave(FD // D, dim=3)
        return full_mask[:, None, ...]

    def restore_full_sequence(self, x, keep_indices, num_patches):
        """Put the kept tokens back in place and fill the rest with mask tokens.

        Returns the (B, num_patches, C) sequence and a (B, num_patches) mask that is True for kept tokens.
        """
        if keep_indices is None:
            assert not self.model_will_mask, "Model will mask, but keep_indices is None. This should not happen."
            return x, None
        B, num_kept, C = x.shape
        device = x.device

        num_masked = num_patches - num_kept
        mask_tokens = self.mask_token.to(device=device, dtype=x.dtype).repeat(B, num_masked, 1)

        restored = x.new_zeros(B, num_patches, C)
        restored_mask = torch.zeros(B, num_patches, dtype=torch.bool, device=device)

        for i in range(B):
            kept_pos = keep_indices[i]
            all_indices = torch.arange(num_patches, device=device)
            mask = torch.ones(num_patches, device=device, dtype=torch.bool)
            mask[kept_pos] = False
            masked_pos = all_indices[mask]

            restored[i, kept_pos] = x[i]
            restored[i, masked_pos] = mask_tokens[i, : len(masked_pos)]
            restored_mask[i, kept_pos] = True

        return (restored, restored_mask)

    def patchify(self, imgs):
        """Loss target: (N, C, D, H, W) -> (N, L, patch_size**3 * C), in the token order of the encoder."""
        p = self.patch_embed_size[0]
        N, C, D, H, W = imgs.shape
        assert D == H == W and D % p == 0
        d = h = w = D // p
        x = imgs.reshape(N, C, d, p, h, p, w, p)
        x = torch.einsum("ncdphqwr->nhdwpqrc", x)
        x = x.reshape(N, h * d * w, p**3 * C)
        return x

    def unpatchify(self, x):
        """Inverse of patchify, for visualisation."""
        p = self.patch_embed_size[0]
        assert len(x.shape) == 3, f"Expected 3D tensor, got {x.dim()}D"
        N, L, patch_dim = x.shape
        C = patch_dim // (p**3)
        d = h = w = round(L ** (1.0 / 3.0))
        assert d * h * w == L
        x = x.reshape(N, h, d, w, p, p, p, C)
        x = torch.einsum("nhdwpqrc->ncdphqwr", x)
        return x.reshape(N, C, d * p, h * p, w * p)

    def normalize_target(self, y):
        """Per-patch normalisation of the target, for norm_pix_loss."""
        mean = y.mean(dim=-1, keepdim=True)
        var = y.var(dim=-1, keepdim=True)
        return (y - mean) / (var + 1.0e-6) ** 0.5, mean, var

    def denormalize_pred(self, pred, y_mean, y_var):
        """Inverse of normalize_target, for visualisation."""
        return pred * (y_var + 1.0e-6) ** 0.5 + y_mean

    @property
    def num_layers(self) -> int:
        return len(self.encoder_eva.blocks) + 2

    def get_layer_id(self, param_name: str) -> int:
        if param_name == "mask_token":
            return self.num_layers
        if param_name.startswith(("head", "decoder_embed", "decoder_eva")):
            return self.num_layers
        if param_name.startswith(("embed", "register_tokens")) or param_name == "encoder_eva.pos_embed":
            return 0
        m = re.match(r"^encoder_eva\.blocks\.(\d+)\.", param_name)
        if m:
            return int(m.group(1)) + 1
        if param_name.startswith("encoder_eva.norm"):
            return len(self.encoder_eva.blocks) + 1
        return 0

    def get_group_role(self, param_name: str) -> str:
        if param_name == "mask_token":
            return "decoder"
        if param_name.startswith(("head", "decoder_embed", "decoder_eva")):
            return "decoder"
        return "encoder"

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        nwd = {"mask_token"}
        if hasattr(self.encoder_eva, "no_weight_decay"):
            nwd |= {f"encoder_eva.{p}" for p in self.encoder_eva.no_weight_decay()}
        if self.decoder_eva is not None and hasattr(self.decoder_eva, "no_weight_decay"):
            nwd |= {f"decoder_eva.{p}" for p in self.decoder_eva.no_weight_decay()}
        return nwd


# The widths match primus_seg.py and primus_cls.py
def build_primus_mae(
    embed_dim,
    eva_depth,
    eva_numheads,
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size,
    patch_drop_rate,
    drop_path_rate,
    decoder_eva_depth,
    decoder_eva_num_heads,
    decoder_eva_embed_dim,
    norm_pix_loss,
):
    return PrimusMAE(
        input_channels=input_channels,
        embed_dim=embed_dim,
        patch_embed_size=(patch_embed_size,) * len(patch_size),
        num_classes=output_channels,
        eva_depth=eva_depth,
        eva_numheads=eva_numheads,
        input_shape=patch_size,
        drop_path_rate=drop_path_rate,
        scale_attn_inner=True,
        init_values=0.1,
        patch_drop_rate=patch_drop_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_s(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=396,
        eva_depth=12,
        eva_numheads=6,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_b(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=792,
        eva_depth=12,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_m(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=864,
        eva_depth=16,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_l(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=1056,
        eva_depth=24,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_h(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=1248,
        eva_depth=32,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


def primus_g(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    patch_drop_rate=0.0,
    drop_path_rate=0.0,
    decoder_eva_depth=2,
    decoder_eva_num_heads=12,
    decoder_eva_embed_dim=792,
    norm_pix_loss=False,
):
    return build_primus_mae(
        embed_dim=1584,
        eva_depth=32,
        eva_numheads=24,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        patch_drop_rate=patch_drop_rate,
        drop_path_rate=drop_path_rate,
        decoder_eva_depth=decoder_eva_depth,
        decoder_eva_num_heads=decoder_eva_num_heads,
        decoder_eva_embed_dim=decoder_eva_embed_dim,
        norm_pix_loss=norm_pix_loss,
    )


if __name__ == "__main__":
    net = primus_s(1, 1, (64, 64, 64))
