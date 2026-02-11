import torch
import torch.nn as nn
from copy import deepcopy


def load_textual_inversion_embeddings(model, embed_path, device):
    embed_dict = torch.load(embed_path, map_location="cpu")
    placeholder_token = embed_dict["placeholder_token"]
    t1_embedding = embed_dict["t1_embedding"]
    t2_embedding = embed_dict["t2_embedding"]

    num_added = model.tokenizer1.add_tokens(placeholder_token)
    t1_token_id = model.tokenizer1.convert_tokens_to_ids(placeholder_token)
    model.text_encoder.model.transformer.resize_token_embeddings(len(model.tokenizer1))
    model.text_encoder.model.transformer.get_input_embeddings().weight.data[t1_token_id] = t1_embedding.to(device)

    old_vocab_size = len(model.tokenizer2.encoder)
    t2_index = old_vocab_size
    model.tokenizer2.encoder[placeholder_token] = t2_index
    model.tokenizer2.decoder[t2_index] = placeholder_token
    model.tokenizer2.cache[placeholder_token] = placeholder_token

    old_clip_vocab, embed_dim = model.clip_model.token_embedding.weight.shape
    new_embed = nn.Embedding(old_clip_vocab + 1, embed_dim).to(device)
    new_embed.weight.data[:old_clip_vocab] = model.clip_model.token_embedding.weight.data.clone()
    new_embed.weight.data[t2_index] = t2_embedding.to(device)
    model.clip_model.token_embedding = deepcopy(new_embed)

    return placeholder_token
