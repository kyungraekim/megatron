# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Run a single forward pass through a GPT model and save the output logits.

Usage (single GPU):
    python tools/forward_logits.py \
        --load /path/to/checkpoint \
        --tokenizer-type GPT2BPETokenizer \
        --vocab-file /path/to/vocab.json \
        --merge-file /path/to/merges.txt \
        --num-layers 12 --hidden-size 768 --num-attention-heads 12 \
        --max-position-embeddings 1024 \
        --micro-batch-size 1 \
        --prompts "Hello, world!" "The sky is" \
        --output-path logits.pt

Usage (multi-GPU with torchrun):
    torchrun --nproc_per_node=4 tools/forward_logits.py \
        --tensor-model-parallel-size 2 \
        --pipeline-model-parallel-size 2 \
        [... same flags ...]

The saved file (written by rank 0) is a dict:
    {
        "prompts":  ["Hello, world!", ...],          # list[str]
        "tokens":   [[1, 2, 3, ...], ...],           # list[list[int]]
        "logits":   torch.Tensor [B, T, vocab_size], # float32 CPU
    }
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from functools import partial

from megatron.core import mpu
from megatron.core.inference.communication_utils import broadcast_from_last_pipeline_stage
from megatron.training import get_args, get_model, get_tokenizer, print_rank_0
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron

from gpt_builders import gpt_builder  # noqa: E402
from model_provider import model_provider  # noqa: E402


# ---------------------------------------------------------------------------
# Extra CLI arguments
# ---------------------------------------------------------------------------

def _add_forward_logits_args(parser):
    group = parser.add_argument_group(title="forward-logits")
    group.add_argument(
        "--prompts",
        nargs="+",
        default=["Hello, world!"],
        help="One or more input prompts to run forward pass on.",
    )
    group.add_argument(
        "--output-path",
        default="logits.pt",
        help="Where to save the .pt file (written by rank 0).",
    )
    return parser


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------

def _build_inputs(tokens_list: list, device: torch.device):
    """Right-pad token lists to equal length and build position ids.

    Returns:
        input_ids:    LongTensor [B, T]
        position_ids: LongTensor [B, T]
    """
    max_len = max(len(t) for t in tokens_list)
    padded = [t + [0] * (max_len - len(t)) for t in tokens_list]
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    position_ids = (
        torch.arange(max_len, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(len(tokens_list), -1)
    )
    return input_ids, position_ids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@torch.inference_mode()
def main():
    initialize_megatron(
        extra_args_provider=_add_forward_logits_args,
        args_defaults={
            "no_load_rng": True,
            "no_load_optim": True,
            "micro_batch_size": 1,
            "exit_on_missing_checkpoint": True,
        },
    )

    args = get_args()
    tokenizer = get_tokenizer()

    # ---- Build model and load checkpoint ------------------------------------
    model = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
    load_checkpoint(model, None, None, strict=False)
    model = model[0]
    model.eval()

    # ---- Tokenise -----------------------------------------------------------
    prompts = args.prompts
    tokens_list = [tokenizer.tokenize(p) for p in prompts]

    print_rank_0(f"Running forward pass for {len(prompts)} prompt(s).")
    for i, (p, t) in enumerate(zip(prompts, tokens_list)):
        print_rank_0(f"  [{i}] '{p}' → {len(t)} tokens")

    # ---- Forward pass -------------------------------------------------------
    device = torch.cuda.current_device()
    input_ids, position_ids = _build_inputs(tokens_list, device)

    # labels=None → model returns logits [B, T, padded_vocab_size] on the last
    # PP stage.  runtime_gather_output=True collects logits across TP shards.
    # Flash/fused attention backends build causal masks internally, so
    # attention_mask=None is correct for those backends.
    logits = model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=None,
        labels=None,
        runtime_gather_output=True,
    )

    # ---- Broadcast logits from last PP stage to all ranks -------------------
    batch_size = len(prompts)
    seq_len = input_ids.shape[1]
    vocab_size = tokenizer.vocab_size

    # Trim any vocab padding before broadcasting to save bandwidth.
    if mpu.is_pipeline_last_stage(ignore_virtual=True) and logits is not None:
        logits = logits[:, :, :vocab_size].contiguous()

    logits = broadcast_from_last_pipeline_stage(
        size=[batch_size, seq_len, vocab_size],
        dtype=torch.float32,
        tensor=logits.float() if mpu.is_pipeline_last_stage(ignore_virtual=True) else None,
    )

    # ---- Save (rank 0 only) -------------------------------------------------
    if torch.distributed.get_rank() == 0:
        output = {
            "prompts": prompts,
            "tokens": tokens_list,
            "logits": logits.cpu(),
        }
        torch.save(output, args.output_path)
        print_rank_0(
            f"Logits saved to '{args.output_path}'  "
            f"shape: {list(logits.shape)}  dtype: {logits.dtype}"
        )

    torch.distributed.barrier()
    print_rank_0("Done.")


if __name__ == "__main__":
    main()
