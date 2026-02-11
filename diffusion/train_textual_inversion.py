import os
import argparse
import torch
from tqdm import tqdm

from core.model_loader import load_kandinsky2_1_model
from core.embedding_io import save_learned_embeddings
from training.dataset import TextualInversionDataset
from training.embedding_manager import EmbeddingManager
from training.optimizer import build_optimizer
from training.trainer import TextualInversionTrainer
from training.scheduler import build_scheduler


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--placeholder_token", type=str, required=True)
    parser.add_argument("--initializer_token", type=str, required=True)
    parser.add_argument("--cache_root", type=str, default="/tmp/kandinsky2")
    parser.add_argument("--learnable_property", type=str, default="object")
    parser.add_argument("--output_dir", type=str, default="textual-inversion-output")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--log_embed_frequency", type=int, default=500)
    parser.add_argument("--log_image_frequency", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--prior_cf_scale", type=float, default=4.0)
    parser.add_argument("--prior_steps", type=str, default="5")
    args = parser.parse_args()
    if args.data_root is None:
        raise ValueError("You must specify a train data directory.")
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model = load_kandinsky2_1_model(
        device=args.device,
        task_type="text2img",
        cache_dir=args.cache_root,
    )

    emb_manager = EmbeddingManager(model, args.device)
    t1_place_id, t2_place_id = emb_manager.add_placeholder_token(
        placeholder_token=args.placeholder_token,
        initializer_token=args.initializer_token,
    )
    emb_manager.freeze_all_except_embeddings()

    optimizer = build_optimizer(
        model=model,
        lr=args.learning_rate,
        beta1=args.adam_beta1,
        beta2=args.adam_beta2,
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    scheduler = build_scheduler(
        optimizer=optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=args.epochs,
    )

    dataset = TextualInversionDataset(
        data_root=args.data_root,
        placeholder_token=args.placeholder_token,
        img_size=args.img_size,
        learnable_property=args.learnable_property,
        center_crop=args.center_crop,
    )

    train_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    trainer = TextualInversionTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        emb_manager=emb_manager,
        device=args.device,
        t1_place_id=t1_place_id,
        t2_place_id=t2_place_id,
        prior_cf_scale=args.prior_cf_scale,
        prior_steps=args.prior_steps,
    )

    orig_t1_params = model.text_encoder.model.transformer.get_input_embeddings().weight.data.clone()
    orig_t2_params = model.clip_model.token_embedding.weight.data.clone()
    weight_dtype = model.model.dtype

    progress = tqdm(range(1, args.epochs + 1))
    for epoch in progress:
        model.text_encoder.train()
        model.clip_model.train()
        for batch in train_dataloader:
            loss = trainer.train_step(batch, orig_t1_params, orig_t2_params, weight_dtype)
            progress.set_postfix(loss=loss)

        if epoch % args.log_embed_frequency == 0:
            path = os.path.join(args.output_dir, f"{epoch}_epoch_embeds.bin")
            save_learned_embeddings(model, path, args.placeholder_token, t1_place_id, t2_place_id)

        if args.log_image_frequency > 0 and (epoch % args.log_image_frequency == 0):
            images_root = os.path.join(args.output_dir, "images")
            os.makedirs(images_root, exist_ok=True)
            trainer.save_preview_images(
                os.path.join(images_root, f"{epoch}_epoch.jpg"),
                args.placeholder_token,
            )

    final_path = os.path.join(args.output_dir, "learned_embeds.bin")
    save_learned_embeddings(model, final_path, args.placeholder_token, t1_place_id, t2_place_id)


if __name__ == "__main__":
    main()
