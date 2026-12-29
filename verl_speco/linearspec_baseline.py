# SPDX-License-Identifier: Apache-2.0
"""DSpark native-export batch/model adapter; training is owned by ExportTrainer."""

from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

from verl_speco.backends.dspark_loss import DSparkLossInterface
from verl_speco.trainer.linearspec_tq_source import (
    LinearSpecTQSource,
    checkpoint_digest,
)
from verl_speco.transport.linearspec_protocol import fingerprint, record_key


class DSparkExportBackend(DSparkLossInterface):
    model_type = "dspark"
    use_ulysses_sp = False

    def __init__(self, head):
        self.target_lm_head = SimpleNamespace(fc=SimpleNamespace(weight=head))

    def save_model(self, model, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model.draft_model.config.save_pretrained(directory)
        save_file(
            {
                k: v.detach().contiguous()
                for k, v in model.draft_model.state_dict().items()
            },
            str(directory / "model.safetensors"),
        )

    def restore_model(self, model, directory, device, dtype):
        model.draft_model.load_state_dict(
            load_file(str(Path(directory) / "model.safetensors"), device=str(device)),
            strict=True,
        )


def build_baseline(args, source, contract, device, dtype):
    from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
    from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel

    if (
        contract.get("algorithm") != "dspark-gqa"
        or checkpoint_digest(args.init_draft) != contract["initial_checkpoint_sha256"]
    ):
        raise ValueError("Baseline initializer/algorithm contract mismatch")
    c = contract["model_config"]["target_config"]
    cfg = DSparkConfig(
        hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"],
        num_hidden_layers=4,
        num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        vocab_size=c["vocab_size"],
        target_hidden_size=c["hidden_size"],
        target_num_hidden_layers=c["num_hidden_layers"],
        num_target_layers=c["num_hidden_layers"],
        num_context_layers=1,
        target_layer_ids=[c["num_hidden_layers"] - 5],
        mask_token_id=c["vocab_size"] - 1,
        block_size=args.block_size - 1,
        num_anchors=1,
        markov_rank=args.head_rank,
        draft_attn="gqa",
        rope_theta=c["rope_parameters"]["rope_theta"],
        enable_confidence_head=False,
    )
    draft = DSparkDraftModel(cfg).to(device=device, dtype=dtype)
    with safe_open(
        str(Path(args.init_draft) / "model.safetensors"), framework="pt"
    ) as initial:
        draft.embed_tokens.weight.data.copy_(
            initial.get_tensor("embedding.weight").to(device)
        )
        head = initial.get_tensor("lm_head.weight").to(device)
    draft.freeze_embedding()
    model = DSparkTrainingModel(
        draft,
        block_size=args.block_size - 1,
        num_anchors=1,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        confidence_head_alpha=0.0,
        per_position_loss_weight="dpace",
        dpace_alpha=0.5,
        ce_target_source="target_argmax",
        distribution_loss_impl="eager",
        force_dense_attention=True,
    )

    def example(index):
        fields, tag = source.wait_record(record_key(source.run_id, index))
        if (
            tag.get("algorithm") != "dspark-gqa"
            or tag.get("contract") != fingerprint(contract)
            or tag.get("sequence_no") != index
        ):
            raise ValueError("Baseline record contract mismatch")
        if set(fields) != {"input_ids", "hidden", "last", "anchor"}:
            raise ValueError("Invalid baseline tensor fields")
        batch = {name: value.to(device).clone() for name, value in fields.items()}
        ids, anchor = batch["input_ids"], batch["anchor"]
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or ids.dtype != torch.long
            or batch["hidden"].shape != (*ids.shape, c["hidden_size"])
            or batch["last"].shape != batch["hidden"].shape
            or anchor.shape != (1, 1)
            or anchor.dtype != torch.long
            or batch["hidden"].dtype != dtype
            or batch["last"].dtype != dtype
            or not 0 <= int(anchor.item()) <= ids.shape[1] - args.block_size
        ):
            raise ValueError("Invalid baseline tensor shapes")
        if (
            not torch.isfinite(batch["hidden"]).all()
            or not torch.isfinite(batch["last"]).all()
        ):
            raise ValueError("Nonfinite baseline target hidden states")

        return dict(
            input_ids=ids,
            hidden_states=batch["hidden"],
            target_last_hidden_states=batch["last"],
            last_hidden_state_norm="target_final_norm",
            loss_mask=torch.ones_like(ids, dtype=torch.float32),
            preselected_anchor_positions=anchor,
            preselected_anchor_keep_mask=torch.ones_like(anchor, dtype=torch.bool),
        )

    return model, DSparkExportBackend(head), example


def train_baseline(args, rank, world, local_rank, device, dtype):
    """Compatibility shim; all optimizer steps run in the common trainer."""
    from verl_speco.trainer.export_trainer import ExportTrainer, training_plan

    source = LinearSpecTQSource.from_file(args.tq_config)
    try:
        source.connect()
        contract = source.manifest()
        source.validate_training(args, world, contract)
        model, backend, example = build_baseline(args, source, contract, device, dtype)
        plan = training_plan(
            args, world, contract["model_config"], contract.get("data_sha256"), contract
        )
        ExportTrainer(
            args,
            model,
            backend,
            example,
            plan,
            rank=rank,
            world=world,
            local_rank=local_rank,
            device=device,
            dtype=dtype,
            source=source,
        ).run()
    finally:
        source.close()
