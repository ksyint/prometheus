import torch


def save_learned_embeddings(model, save_path, placeholder_token, t1_place_token_id, t2_place_token_id):
    t1_learned_embed = model.text_encoder.model.transformer.get_input_embeddings().weight[t1_place_token_id].detach().cpu()
    t2_learned_embed = model.clip_model.token_embedding.weight[t2_place_token_id].detach().cpu()
    embed_dict = {
        "placeholder_token": placeholder_token,
        "t1_embedding": t1_learned_embed,
        "t2_embedding": t2_learned_embed,
        "t1_token_id": t1_place_token_id,
        "t2_token_id": t2_place_token_id,
    }
    torch.save(embed_dict, save_path)


def load_learned_embeddings(path):
    return torch.load(path, map_location="cpu")
