import torch
from gardening_tools.modules.networks.components import eva
from torch.utils.checkpoint import checkpoint


class Eva(eva.Eva):
    """gardening_tools' Eva that can also return intermediate block outputs."""

    def forward_features(self, x, return_at=None, norm_intermediates=False):
        """Also returns the outputs of the 1-based blocks in `return_at`, through the final norm if norm_intermediates."""
        if return_at is not None and not all(1 <= block <= len(self.blocks) for block in return_at):
            raise ValueError(f"return_at must be 1-based block indices in 1..{len(self.blocks)}, got {return_at}")
        x, rot_pos_embed, keep_indices = self._pos_embed(x)
        intermediates = []
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and not torch.jit.is_scripting():
                # The reentrant checkpoint does not forward the rope kwarg
                x = checkpoint(blk, x, rope=rot_pos_embed, use_reentrant=False)
            else:
                x = blk(x, rope=rot_pos_embed)
            if return_at is not None and (i + 1) in return_at:
                if norm_intermediates:
                    intermediates.append(self.norm(x))
                else:
                    intermediates.append(x)
        x = self.norm(x)
        return x, keep_indices, intermediates

    def forward(self, x):
        x, keep_indices, _ = self.forward_features(x)
        return x, keep_indices
