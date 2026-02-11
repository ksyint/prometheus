import torch
import torch.nn as nn
from copy import deepcopy


class EmbeddingManager:

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def add_placeholder_token(self, placeholder_token, initializer_token):
        num_added_tokens = self.model.tokenizer1.add_tokens(placeholder_token)
        t1_place_token_id = self.model.tokenizer1.convert_tokens_to_ids(placeholder_token)
        t1_init_token_id = self.model.tokenizer1.convert_tokens_to_ids(initializer_token)

        self.model.text_encoder.model.transformer.resize_token_embeddings(len(self.model.tokenizer1))
        token_embeds = self.model.text_encoder.model.transformer.get_input_embeddings().weight.data
        token_embeds[t1_place_token_id] = token_embeds[t1_init_token_id].clone()

        old_vocab_size = len(self.model.tokenizer2.encoder)
        t2p_index_to_add = old_vocab_size
        self.model.tokenizer2.encoder[placeholder_token] = t2p_index_to_add
        self.model.tokenizer2.decoder[t2p_index_to_add] = placeholder_token
        self.model.tokenizer2.cache[placeholder_token] = placeholder_token

        t2_place_token_id = self.model.tokenizer2.encode(placeholder_token)[0]
        t2_init_token_id = self.model.tokenizer2.encode(initializer_token)[0]

        old_vocab_size_clip, t2_embed_size = self.model.clip_model.token_embedding.weight.shape
        new_embed = nn.Embedding(old_vocab_size_clip + 1, t2_embed_size).to(self.device)
        new_embed.weight.data[:old_vocab_size_clip, :] = self.model.clip_model.token_embedding.weight.data.clone()
        new_embed.weight.data[t2_place_token_id, :] = new_embed.weight.data[t2_init_token_id, :]
        self.model.clip_model.token_embedding = deepcopy(new_embed)

        return t1_place_token_id, t2_place_token_id

    def freeze_all_except_embeddings(self):
        self.model.image_encoder.requires_grad_(False)
        self.model.model.requires_grad_(False)
        self.model.prior.requires_grad_(False)

        self.model.clip_model.token_embedding.requires_grad_(True)
        self.model.clip_model.transformer.requires_grad_(False)

        self.model.text_encoder.model.transformer.get_input_embeddings().requires_grad_(True)
        self.model.text_encoder.model.transformer.embeddings.position_embeddings.requires_grad_(False)
        self.model.text_encoder.model.transformer.embeddings.token_type_embeddings.requires_grad_(False)
        self.model.text_encoder.model.transformer.encoder.requires_grad_(False)
        self.model.text_encoder.model.transformer.pooler.requires_grad_(False)
        self.model.text_encoder.model.LinearTransformation.requires_grad_(False)
