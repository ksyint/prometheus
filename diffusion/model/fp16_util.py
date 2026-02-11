import torch
import torch.nn as nn


def convert_module_to_f16(module):
    for p in module.parameters():
        p.data = p.data.half()
    for buf in module.buffers():
        buf.data = buf.data.half()


def convert_module_to_f32(module):
    for p in module.parameters():
        p.data = p.data.float()
    for buf in module.buffers():
        buf.data = buf.data.float()


class MixedPrecisionModule(nn.Module):
    def __init__(self, module, use_fp16=False):
        super().__init__()
        self.module = module
        self.use_fp16 = use_fp16

    def forward(self, *args, **kwargs):
        if self.use_fp16:
            with torch.cuda.amp.autocast():
                return self.module(*args, **kwargs)
        return self.module(*args, **kwargs)
