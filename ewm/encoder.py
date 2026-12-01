"""Visual latent z_t: frozen LeWM ViT patch tokens (RGB) + aligned depth patch statistics.

The head image (96x128) is resized to 168x224 so that the pretrained 14-px ViT patches form a
12x16 grid aligned with 8x8-pixel image cells. 2x2 patches are pooled into the 6x8 token grid
(16x16 pixels per token). Each token also carries a 4x4 grid of mean depth and depth validity
for its 16x16 region. The encoder is frozen: the visual reference space stays fixed while the
event update, both prediction levels and the readouts are learned on top of it.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import ViTConfig, ViTModel
from . import LEWM_WEIGHTS

GRID = (6, 8)
RGB_DIM = 192
DEPTH_DIM = 32
DIM = RGB_DIM + DEPTH_DIM
CTX_TOKENS = 192          # unpooled 12x16 patch grid (8x8 pixels per token), visual level context
CTX_DIM = RGB_DIM + 8     # + 2x2 depth mean/valid per token


class FrozenLeWMEncoder(nn.Module):

    def __init__(self, weights=LEWM_WEIGHTS):
        super().__init__()
        cfg = ViTConfig(image_size=224, patch_size=14, num_channels=3, hidden_size=192,
                        num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                        hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
        self.vit = ViTModel(cfg, add_pooling_layer=False)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.vit.load_state_dict({k[len('encoder.'):]: v for k, v in state.items()
                                  if k.startswith('encoder.')}, strict=True)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):  # always frozen / eval
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb, depth, valid, context=False):
        """rgb uint8 (B,96,128,3); depth metres (B,96,128); valid bool (B,96,128) -> (B,48,224);
        context=True also returns the unpooled tokens (B,192,200) read by the visual level."""
        b = rgb.shape[0]
        x = rgb.permute(0, 3, 1, 2).float() / 255.
        x = F.interpolate(x, size=(168, 224), mode='bilinear', antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        full = self.vit(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        full = full.transpose(1, 2).reshape(b, RGB_DIM, 12, 16)
        tokens = F.avg_pool2d(full, 2).flatten(2).transpose(1, 2)  # (B,48,192)
        v = valid.float()[:, None]
        d = depth.float()[:, None] * v
        count = F.avg_pool2d(v, 4)  # (B,1,24,32) valid fraction per 4x4 px cell
        mean_depth = F.avg_pool2d(d, 4) / count.clamp_min(1e-6)

        def per_token(m, rows, cols, k):  # (B,1,24,32) -> (B,rows*cols,k*k): kxk cells inside each token
            m = m.reshape(b, rows, k, cols, k).permute(0, 1, 3, 2, 4)
            return m.reshape(b, rows * cols, k * k)

        pooled = torch.cat((tokens, per_token(mean_depth, 6, 8, 4), per_token(count, 6, 8, 4)), -1)
        if not context:
            return pooled
        ctx = torch.cat((full.flatten(2).transpose(1, 2), per_token(mean_depth, 12, 16, 2),
                         per_token(count, 12, 16, 2)), -1)
        return pooled, ctx
