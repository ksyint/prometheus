import torch


def build_optimizer(model, lr=1e-4, beta1=0.9, beta2=0.999, weight_decay=1e-2, eps=1e-8):
    params = (
        list(model.text_encoder.model.transformer.get_input_embeddings().parameters()) +
        list(model.clip_model.token_embedding.parameters())
    )
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=eps,
    )
    return optimizer
