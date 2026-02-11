import torch
import torch.nn as nn
from transformers import AutoModel


class AttentionPooling(nn.Module):
    def __init__(self, num_heads, embed_dim, output_dim):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, output_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.permute(1, 0, 2)
        query = self.positional_embedding.unsqueeze(0).expand(x.shape[1], -1, -1).permute(1, 0, 2)
        attn_output, _ = torch.nn.functional.multi_head_attention_forward(
            query=query, key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.out_proj.weight,
            out_proj_bias=self.out_proj.bias,
            training=self.training,
        )
        return attn_output.squeeze(0)


class MultiClipEncoder(nn.Module):
    def __init__(self, model_path, in_features=1024, out_features=768):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_path)
        self.LinearTransformation = nn.Linear(in_features, out_features)

    def forward(self, tokens, mask):
        output = self.model(input_ids=tokens, attention_mask=mask)
        full_emb = output.last_hidden_state
        pooled_emb = output.pooler_output
        full_emb = self.LinearTransformation(full_emb)
        pooled_emb = self.LinearTransformation(pooled_emb)
        return full_emb, pooled_emb


class TextEncoder(nn.Module):
    def __init__(self, model_path, model_name="multiclip", in_features=1024, out_features=768, **kwargs):
        super().__init__()
        if model_name == "multiclip":
            self.model = MultiClipEncoder(model_path, in_features, out_features)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def forward(self, tokens, mask):
        return self.model(tokens, mask)
