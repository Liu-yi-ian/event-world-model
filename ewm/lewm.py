"""Building blocks imported from the unmodified LeWorldModel source (research/external/le-wm)."""
import importlib.util
import sys
import torch.nn.functional as F
from . import RESEARCH

_spec = importlib.util.spec_from_file_location('lewm_module', RESEARCH / 'external/le-wm/module.py')
lewm = importlib.util.module_from_spec(_spec)
sys.modules['lewm_module'] = lewm
_spec.loader.exec_module(lewm)

ConditionalBlock = lewm.ConditionalBlock
Embedder = lewm.Embedder
modulate = lewm.modulate


class SpatialBlock(ConditionalBlock):
    """LeWM AdaLN-zero block with non-causal attention over spatial (and query-time) tokens.

    The upstream block always calls causal attention, which is only meaningful for its
    single-token-per-frame sequences. Parameters and structure are identical.
    """

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1))
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), causal=False)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
