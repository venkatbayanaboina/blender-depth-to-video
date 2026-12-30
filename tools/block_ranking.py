"""Find out which transformer blocks of LTX-2.x matter least.

For moments taken from real clips, compares the model's answer with some blocks skipped to its
full answer. All the skips are tested in a single pass over the blocks: every variant shares the
work up to its first skipped block, and each compressed block is unpacked only once.

Needs a video-only model loaded with ltx_gguf.load_transformer.
"""
import time
from contextlib import contextmanager
from dataclasses import replace

import torch

import ltx_gguf
from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType


class _Enough(Exception):
    pass


def capture_moments(model, steps, **generate_args):
    """Start making a clip and keep what the model is asked at the given steps (0 is the first)."""
    moments, step = [], 0

    def keep(_model, args, kwargs):
        nonlocal step
        if step in steps:
            moments.append(kwargs.get("video", args[0] if args else None))
        step += 1
        if step > max(steps):
            raise _Enough

    hook = model.register_forward_pre_hook(keep, with_kwargs=True)
    try:
        ltx_gguf.generate(model, audio=False, **generate_args)
    except _Enough:
        pass
    finally:
        hook.remove()
    if len(moments) != len(set(steps)):
        raise ValueError(f"got {len(moments)} moments for steps {steps}")
    return moments


@torch.inference_mode()
def compare_skips(model, moments, skips, progress=None):
    """How much the model's answer changes when blocks are skipped.

    `skips` is a list of sets of block numbers. Returns one list per moment with one number per
    set: the size of the change divided by the size of the full answer (0 means no change).
    """
    ltx_gguf._use_low_memory_attention()
    blocks = model.transformer_blocks
    skips = [frozenset(s) for s in skips]
    if any(not s or min(s) < 0 or max(s) >= len(blocks) for s in skips):
        raise ValueError(f"each set needs block numbers from 0 to {len(blocks) - 1}")

    inputs = [model.video_args_preprocessor.prepare(m, None) for m in moments]
    nothing = [BatchedPerturbationConfig.empty(a.x.shape[0], len(blocks), a.x.device, a.x.dtype) for a in inputs]
    full = [a.x for a in inputs]
    variants = [{} for _ in moments]   # per moment: skip set number -> its own version of the video
    total = len(moments) * sum(1 + sum(min(s) < n and n not in s for s in skips) for n in range(len(blocks)))
    done, start = 0, time.time()

    for n, block in enumerate(blocks):
        with ltx_gguf.unpack(block):
            for i, args in enumerate(inputs):
                args = model.block_input_processor(
                    args, nothing[i], n,
                    self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
                    cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN)
                for k, s in enumerate(skips):
                    if min(s) == n:
                        variants[i][k] = full[i]            # from here on it differs from the full model
                    elif min(s) < n and n not in s:
                        variants[i][k] = block(video=replace(args, x=variants[i][k]), audio=None)[0].x
                        done += 1
                full[i] = block(video=replace(args, x=full[i]), audio=None)[0].x
                done += 1
        if progress:
            progress(n + 1, len(blocks), (time.time() - start) * (total - done) / done)

    def answer(i, x):
        return model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, x,
                                     inputs[i].timestep_embedding).float()

    changes = []
    for i in range(len(moments)):
        reference = answer(i, full[i])
        changes.append([((answer(i, variants[i][k]) - reference).norm() / reference.norm()).item()
                        for k in range(len(skips))])
    return changes


@contextmanager
def without_blocks(model, removed):
    """Use the model with some blocks taken out."""
    everything = model.transformer_blocks
    model.transformer_blocks = torch.nn.ModuleList(b for n, b in enumerate(everything) if n not in set(removed))
    try:
        yield model
    finally:
        model.transformer_blocks = everything


def evenly_spaced(count, blocks):
    """`count` block numbers spread over the model, leaving out the first and last block."""
    return [round((i + 1) * (blocks - 1) / (count + 1)) for i in range(count)]
