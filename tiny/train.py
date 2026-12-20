"""
Train a language model on ~100M tokens with val loss evaluation.
Code is based on Nanochat (https://github.com/karpathy/nanochat), with modifications to support the slowrun setting.
Made for the Tiny Track of the NanoGPT Slowrun benchmark.

This is the 2x-recurrence variant (recurrent latent-state model with a scheduled
number of network passes), extended with:
  * fp8 multi-token prediction (MTP) via the fused softcapped CE CUDA kernel,
  * full-layer exclusive self-attention (xsa_mode="all"),
  * every-step first-order meta-gradient on the trunk MLP matrices, and
  * shared GPT-2 BPE merge-tree embedding composition for wte and lm_head
    (baked to static [V, D] tables for zero serving overhead).

Usage:
    torchrun --standalone --nproc_per_node=8 tiny/train.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import math
import time
import json
import argparse
import sys
import shutil
from types import SimpleNamespace
from dataclasses import dataclass
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import wandb
import numpy as np

import tiktoken

# Bind this rank to its GPU *before* importing cuda_kernels: that module compiles the
# fused CE CUDA kernel at import time, and torch.cuda._compile_kernel binds the
# resulting function to whatever CUDA context is current. Without this, every rank
# compiles against cuda:0, and non-zero ranks later hit "CUDA error: invalid resource
# handle" when launching the kernel on their own device.
if "LOCAL_RANK" in os.environ:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

# Custom CUDA/Triton kernels (fused fp8 softcapped CE with MTP). Imported here, after the
# device bind above, because the CE kernel is compiled against the current CUDA context.
from cuda_kernels import CE_KERNEL_VOCAB_SIZE, FusedSoftcappedCrossEntropy

_script_start = time.time()

# =============================================================================
# CLI arguments
# =============================================================================

parser = argparse.ArgumentParser(description="Train GPT model")
parser.add_argument("--device-batch-size", type=int, default=32)
parser.add_argument("--num-epochs", type=int, default=15)
parser.add_argument("--patience", type=int, default=-1)
parser.add_argument("--run-name", type=str, default=None,
                    help="Run name under runs/ (default: random 6-char string)")
parser.add_argument("--scalar-lr", type=float, default=0.25)
parser.add_argument("--matrix-lr", type=float, default=0.04)
parser.add_argument("--embedding-lr", type=float, default=0.15)
parser.add_argument("--unembedding-lr", type=float, default=0.001)
parser.add_argument("--weight-decay", type=float, default=0.8)
# WD follows a 3-phase schedule: hold → decay → ramp
#   [0, wd-phase1-epoch]:          hold at --weight-decay
#   [wd-phase1-epoch, wd-phase2-epoch]: decay to --wd-mid
#   [wd-phase2-epoch, num-epochs]:      ramp up to --wd-end
parser.add_argument("--wd-phase1-epoch", type=int, default=2)
parser.add_argument("--wd-phase2-epoch", type=int, default=8)
parser.add_argument("--wd-mid", type=float, default=0.1)
parser.add_argument("--wd-end", type=float, default=0.93)
parser.add_argument("--warmup-ratio", type=float, default=0.0)
parser.add_argument("--warmdown-ratio", type=float, default=0.4)
parser.add_argument("--total-batch-size", type=int, default=524288)
parser.add_argument("--save-result", type=str, default="")
parser.add_argument("--n_layer", type=int, default=16)
parser.add_argument(
    "--num-iterations",
    type=int,
    default=2,
    help="Maximum recurrent iterations through the network",
)
parser.add_argument(
    "--iteration-schedule",
    type=str,
    default="late-transition",
    choices=["constant", "late-transition"],
    help="Schedule recurrent iterations over training",
)
parser.add_argument(
    "--min-iterations",
    type=int,
    default=1,
    help="Initial recurrent iterations for non-constant schedules",
)
parser.add_argument(
    "--iteration-transition-ratio",
    type=float,
    default=0.3,
    help=(
        "Fraction of training spent at --num-iterations for late-transition "
        "schedules; kept separate from LR warmdown"
    ),
)
parser.add_argument("--n_head", type=int, default=8)
parser.add_argument("--n_embd", type=int, default=1024)
parser.add_argument("--lr_multiplier", type=float, default=0.8)
parser.add_argument("--input_bin", type=str, default=None)
parser.add_argument("--input_val_bin", type=str, default=None)
parser.add_argument("--output_json", type=str, default=None)
parser.add_argument("--wandb_group", type=str, default=None)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--update-ema-every", type=int, default=10)
parser.add_argument("--ema-decay-per-epoch", type=float, default=0.15)
parser.add_argument("--swa-last-epochs", type=int, default=4,
                    help="SWA: cosine-cycle LR in last N epochs for checkpoint diversity (0=off)")
parser.add_argument("--no-doc-shuffle", action="store_true",
                    help="Disable per-epoch document reshuffling (still shuffles batch order)")
parser.add_argument("--max-train-steps", type=int, default=3040,
                    help="Stop after this many optimizer steps. Use 0 to train for all epochs.")
parser.add_argument("--xsa-mode", choices=("off", "first6", "all"), default="all",
                    help="Exclusive self-attention schedule.")
parser.add_argument("--mtp-predict", type=int, default=3,
                    help="MTP: number of future tokens predicted from each position (1 = plain next-token).")
parser.add_argument("--mtp-anneal-frac", type=float, default=0.66,
                    help="Fraction of training over which the extra MTP heads decay to zero weight.")
# --- every-step meta-gradient step (default for this entry; --mg-every 0 = entry 14) ---
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--mg-every", type=int, default=1, help="meta-gradient step every N steps (1 = every step, the record; 0 = off = entry 14)")
parser.add_argument("--mg-step-norm", type=float, default=0.5, help="L2 norm of the temporary step on the plastic matrices")
parser.add_argument("--mg-step-schedule", type=str, default="const", choices=["const", "lr"])
parser.add_argument("--mg-plastic", type=str, default="mlp_all", choices=["matrix_all", "mlp_all"])
# --- shared GPT-2 BPE merge-tree embedding composer (default for this entry; --no-comp-bpe = entry 15) ---
parser.add_argument("--no-comp-bpe", action="store_true",
                    help="Disable shared BPE merge-tree composer on wte/lm_head (reverts to entry 15)")
parser.add_argument("--comp-tree-hid", type=int, default=256)
parser.add_argument("--comp-mlp-hid", type=int, default=1536)
parser.add_argument("--comp-lr", type=float, default=0.04)
parser.add_argument("--comp-base-lr", type=float, default=0.03)
parser.add_argument("--comp-wd", type=float, default=0.4)
parser.add_argument("--comp-dropout", type=float, default=0.1)
parser.add_argument("--comp-wte-scale-max", type=float, default=0.05)
parser.add_argument("--comp-lm-scale-max", type=float, default=0.032)
args = parser.parse_args()

# Resolve output path
if args.output_json and not args.save_result:
    args.save_result = args.output_json

# =============================================================================
# Hyperparameters
# =============================================================================

# RLM
NUM_ITERATIONS = args.num_iterations

# Architecture
N_EMBD = args.n_embd if args.n_embd is not None else 768
N_HEAD = args.n_head if args.n_head is not None else 6
HEAD_DIM = N_EMBD // N_HEAD
if NUM_ITERATIONS < 1:
    raise ValueError("--num-iterations must be >= 1")
ITERATION_TRANSITION_RATIO = min(max(args.iteration_transition_ratio, 0.0), 1.0)
if args.iteration_schedule != "constant":
    if args.min_iterations < 1:
        raise ValueError("--min-iterations must be >= 1")
    if args.min_iterations > NUM_ITERATIONS:
        raise ValueError("--min-iterations must be <= --num-iterations")
DEPTH = args.n_layer
MAX_SEQ_LEN = 2048
WINDOW_PATTERN = "SSSL"
TOTAL_BATCH_SIZE = args.total_batch_size
EVAL_TOKENS = 10_000_000
DATA_DIR = "fineweb_data"
BOS_ID = 50256  # <|endoftext|>
RUNS_DIR = "runs"

# Base optimizer hyperparameters
BASE_MATRIX_LR = args.matrix_lr
BASE_SCALAR_LR = args.scalar_lr
BASE_EMBEDDING_LR = args.embedding_lr
BASE_UNEMBEDDING_LR = args.unembedding_lr

# Apply LR multiplier if provided (scales all LRs uniformly)
_lr_mult = args.lr_multiplier if args.lr_multiplier is not None else 1.0
MATRIX_LR = BASE_MATRIX_LR * _lr_mult
UNEMBEDDING_LR = BASE_UNEMBEDDING_LR * _lr_mult
EMBEDDING_LR = BASE_EMBEDDING_LR * _lr_mult
SCALAR_LR = BASE_SCALAR_LR * _lr_mult

WEIGHT_DECAY = args.weight_decay
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = args.warmup_ratio
WARMDOWN_RATIO = args.warmdown_ratio
FINAL_LR_FRAC = 0.0
TRAIN_BACKPROP_ITERATIONS = 1
if TRAIN_BACKPROP_ITERATIONS < 1:
    raise ValueError("TRAIN_BACKPROP_ITERATIONS must be >= 1")

# Multi-token prediction (MTP) ------------------------------------------------
# fp8 scales for the fused softcapped cross-entropy kernel.
MTP_X_S = 100 / 448
MTP_W_S = 1.6 / 448
MTP_GRAD_S = 0.75 / 448

# Per-offset loss weights: predict targets[t], targets[t+1], ... with these weights.
# Extra offsets anneal to zero over training so it ends as plain next-token prediction.
MTP_START_WEIGHTS = [1.0, 0.5, 0.25, 0.125]

# =============================================================================
# Utilities
# =============================================================================

def get_dist_info():
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        return True, int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    return False, 0, 0, 1

def print0(s="", **kwargs):
    if int(os.environ.get('RANK', 0)) == 0:
        print(s, **kwargs)

@dataclass(frozen=True)
class IterationScheduleStage:
    start_frac: float
    end_frac: float
    iterations: int


@dataclass(frozen=True)
class IterationSchedule:
    stages: tuple
    avg_iterations: float


def build_iteration_schedule(
    schedule_name,
    min_iterations,
    max_iterations,
    n_layer,
    transition_ratio,
):
    if max_iterations < 1:
        raise ValueError("--num-iterations must be >= 1")
    if n_layer <= 0:
        raise ValueError("--n_layer must be > 0")

    if schedule_name == "constant":
        avg_iterations = float(max_iterations)
        return IterationSchedule(
            stages=(IterationScheduleStage(0.0, 1.0, max_iterations),),
            avg_iterations=avg_iterations,
        )

    if min_iterations < 1:
        raise ValueError("--min-iterations must be >= 1")
    if min_iterations > max_iterations:
        raise ValueError("--min-iterations must be <= --num-iterations")

    transition_duration = min(max(transition_ratio, 0.0), 1.0)

    if min_iterations == max_iterations or transition_duration >= 1.0 - 1e-9:
        stages = (IterationScheduleStage(0.0, 1.0, max_iterations),)
    elif transition_duration <= 1e-9:
        stages = (IterationScheduleStage(0.0, 1.0, min_iterations),)
    else:
        transition_start = 1.0 - transition_duration
        stages = (
            IterationScheduleStage(0.0, transition_start, min_iterations),
            IterationScheduleStage(transition_start, 1.0, max_iterations),
        )
    avg_iterations = sum(
        (stage.end_frac - stage.start_frac) * stage.iterations
        for stage in stages
    )
    return IterationSchedule(
        stages=stages,
        avg_iterations=avg_iterations,
    )


def get_scheduled_iterations(schedule, step, total_steps):
    if total_steps <= 0:
        return schedule.stages[-1].iterations
    frac = min(max(step / total_steps, 0.0), 1.0)
    for stage in schedule.stages:
        if frac < stage.end_frac or stage is schedule.stages[-1]:
            return stage.iterations
    return schedule.stages[-1].iterations


def format_iteration_schedule(schedule):
    return ", ".join(
        f"{stage.start_frac:.3f}-{stage.end_frac:.3f}: {stage.iterations}x"
        for stage in schedule.stages
    )


def iteration_schedule_counts(schedule):
    return tuple(dict.fromkeys(stage.iterations for stage in schedule.stages))


def get_expected_scheduled_iterations(schedule, step, total_steps):
    return float(get_scheduled_iterations(schedule, step, total_steps))


ITERATION_SCHEDULE = build_iteration_schedule(
    args.iteration_schedule,
    args.min_iterations,
    NUM_ITERATIONS,
    DEPTH,
    ITERATION_TRANSITION_RATIO,
)

class DummyWandb:
    def __init__(self): self.summary = {}
    def log(self, *a, **kw): pass
    def finish(self): pass

class TeeStream:
    """Save terminal output to file."""
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")
    def write(self, data):
        for stream in self.streams: stream.write(data)
        return len(data)
    def flush(self):
        for stream in self.streams: stream.flush()
    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)
    def fileno(self):
        return self.streams[0].fileno()

def resolve_run_dir(run_name):
    if run_name:
        actual_run_name = run_name
    else:
        actual_run_name = time.strftime('%Y%m%d_%H%M%S')
    return actual_run_name, os.path.join(RUNS_DIR, actual_run_name)

# =============================================================================
# Flash Attention (FA3 on Hopper, SDPA fallback elsewhere)
# =============================================================================
def _load_fa3():
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel
        return get_kernel('kernels-community/flash-attn3', version=1)
    except ImportError:
        print0("Warning: kernels package not found. Install with: pip install -U kernels")
        return None
    except Exception as e:
        print0(f"Warning: Failed to load FA3 kernel: {e}")
        return None

_fa3 = _load_fa3()

def _sdpa_attention(q, k, v, window_size, enable_gqa):
    Tq, Tk = q.size(2), k.size(2)
    window = window_size[0]
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    if Tq == 1:
        if window >= 0 and window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:, :], v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """Flash Attention for training. q,k,v: (B, T, H, D)."""
    if _fa3 is not None:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)

flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)

# =============================================================================
# GPT Model
# =============================================================================

@dataclass
class GPTConfig:
    sequence_len: int = MAX_SEQ_LEN
    vocab_size: int = 32768
    n_layer: int = DEPTH
    n_head: int = N_HEAD
    n_kv_head: int = N_HEAD
    n_embd: int = N_EMBD
    window_pattern: str = WINDOW_PATTERN
    dropout: float = 0.05
    device_batch_size: int = 32
    xsa_mode: str = "all"
    xsa_eps: float = 1e-4
    num_iterations: int = NUM_ITERATIONS
    comp_bpe: bool = True
    comp_tree_hid: int = 256
    comp_mlp_hid: int = 1536
    comp_lr: float = 0.04
    comp_base_lr: float = 0.03
    comp_wd: float = 0.4
    comp_dropout: float = 0.1
    comp_wte_scale_max: float = 0.05
    comp_lm_scale_max: float = 0.032

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

def has_ve(layer_idx, n_layer):
    """Value Embedding on alternating layers, last layer always included."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        # Per-head attention gate: enables context-based attention no-op
        self.attn_gate_channels = 12
        self.attn_gate = nn.Linear(self.attn_gate_channels, self.n_head, bias=False)
        # Determine if this is a long-window layer for partial key offset
        pattern = config.window_pattern.upper()
        char = pattern[layer_idx % len(pattern)]
        self.use_key_offset = (char == 'L') or (layer_idx == config.n_layer - 1)
        self.xsa_eps = config.xsa_eps

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        # Value residual (ResFormer)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        # Partial key offset: shift stationary dims forward by 1 on long-window layers
        if self.use_key_offset and T > 1:
            k[:, 1:, :, self.head_dim // 2:] = k[:, :-1, :, self.head_dim // 2:].clone()
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        if xsa_alpha is not None:
            v_ref = v
            if self.n_kv_head != self.n_head:
                v_ref = v_ref.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
            alpha = torch.tanh(xsa_alpha).type_as(y).view(1, 1, self.n_head, 1)
            # clamp first then sqrt for stability around 0
            v_hat = v_ref / v_ref.square().sum(dim=-1, keepdim=True).clamp_min(self.xsa_eps ** 2).sqrt()
            xsa_coeff = ((y * v_hat).sum(dim=-1, keepdim=True)) * alpha
            y = torch.addcmul(y, v_hat, xsa_coeff, value=-1.0)
        # Per-head attention gate (sparse gated attention, zero-init → sigmoid(0)=0.5 at start)
        y = y * torch.sigmoid(self.attn_gate(x[..., :self.attn_gate_channels])).unsqueeze(-1)
        y = y.contiguous().view(B, T, -1)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 256 * ((8 * config.n_embd // 3 + 255) // 256)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, xsa_alpha=xsa_alpha)
        x = x + self.mlp(norm(x))
        return x


class CastedLinearT(nn.Module):
    """Linear layer with weight stored as (in_features, out_features) — matches the layout
    expected by FusedSoftcappedCrossEntropy without any transpose at call time."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x):
        return x @ self.weight.type_as(x)


def build_gpt2_bpe_tree(encoder):
    """Build deterministic binary BPE merge tree for GPT-2 (50,257 tokens, 257 leaves, 8 levels)."""
    ranks = encoder._mergeable_ranks
    inv = {v: k for k, v in ranks.items()}
    vocab_size = encoder.n_vocab

    children = {}
    depth = {}
    for tid in range(vocab_size):
        bs = inv.get(tid)
        if bs is None or len(bs) == 1:
            depth[tid] = 0
        else:
            parts = [bytes([b]) for b in bs]
            while len(parts) > 2:
                best_r, best_i = 10**9, -1
                for i in range(len(parts) - 1):
                    r = ranks.get(parts[i] + parts[i + 1], 10**9)
                    if r < best_r:
                        best_r, best_i = r, i
                parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
            children[tid] = (ranks[parts[0]], ranks[parts[1]])

    for tid in sorted(children.keys()):
        l_id, r_id = children[tid]
        depth[tid] = max(depth[l_id], depth[r_id]) + 1

    max_depth = max(depth.values())
    level_nodes = [[] for _ in range(max_depth + 1)]
    for tid in range(vocab_size):
        level_nodes[depth[tid]].append(tid)

    topo_idx = {}
    cur = 0
    for tid in level_nodes[0]:
        topo_idx[tid] = cur
        cur += 1

    level_pairs = []
    for d_lvl in range(1, max_depth + 1):
        lt, rt = [], []
        for tid in level_nodes[d_lvl]:
            l_id, r_id = children[tid]
            lt.append(topo_idx[l_id])
            rt.append(topo_idx[r_id])
            topo_idx[tid] = cur
            cur += 1
        level_pairs.append((torch.tensor(lt, dtype=torch.long), torch.tensor(rt, dtype=torch.long)))

    assert cur == vocab_size, f"Expected {vocab_size} nodes, got {cur}"
    vid_to_topo = torch.tensor([topo_idx[tid] for tid in range(vocab_size)], dtype=torch.long)
    leaf_tids = torch.tensor(level_nodes[0], dtype=torch.long)
    return len(level_nodes[0]), leaf_tids, vid_to_topo, level_pairs


class _RowShardAllGather(torch.autograd.Function):
    """Gather row-sharded [V/W, D] -> [V, D]; backward uses reduce_scatter(SUM) so
    DistMuonAdamW's AVG yields the exact unsharded mean-loss gradient."""
    @staticmethod
    def forward(ctx, x_local):
        if dist.is_initialized() and dist.get_world_size() > 1:
            ws = dist.get_world_size()
            x_c = x_local.contiguous()
            out = torch.empty((ws * x_c.size(0), x_c.size(1)), dtype=x_c.dtype, device=x_c.device)
            dist.all_gather_into_tensor(out, x_c)
            ctx.world_size = ws
            ctx.local_rows = x_c.size(0)
            return out
        ctx.world_size = 1
        return x_local

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.world_size > 1:
            g_c = grad_out.contiguous()
            grad_local = torch.empty((ctx.local_rows, g_c.size(1)), dtype=g_c.dtype, device=g_c.device)
            dist.reduce_scatter_tensor(grad_local, g_c, op=dist.ReduceOp.SUM)
            return grad_local
        return grad_out


class _ShardedVocabCenter(torch.autograd.Function):
    """Differentiable zero-mean centering across valid vocab rows (4 KB all_reduce)."""
    @staticmethod
    def forward(ctx, x_local, valid_mask_local, vocab_size):
        vm = valid_mask_local
        s = (x_local.float() * vm).sum(dim=0, keepdim=True)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
        mean = (s / float(vocab_size)).to(x_local.dtype)
        ctx.save_for_backward(vm)
        ctx.vocab_size = float(vocab_size)
        return x_local - mean * vm.to(x_local.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (vm,) = ctx.saved_tensors
        s = (grad_out.float() * vm).sum(dim=0, keepdim=True)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
        mean_g = (s / ctx.vocab_size).to(grad_out.dtype)
        return grad_out - mean_g * vm.to(grad_out.dtype), None, None


class _CompBlock(nn.Module):
    """Residual RMSNorm -> ReLU^2 MLP block for compositional embedding tables.
    Avoids '.mlp.' in parameter names so the MG plastic-matrix filter excludes the composer."""
    def __init__(self, d, hid, dropout=0.0):
        super().__init__()
        self.c_fc = nn.Linear(d, hid, bias=False)
        self.c_proj = nn.Linear(hid, d, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x):
        return x + self.drop(self.c_proj(F.relu(self.c_fc(norm(x))).square())).to(x.dtype)


class GPT2TreeComposer(nn.Module):
    """Shared GPT-2 BPE merge tree + row-sharded additive residuals for wte and lm_head.
    Centering follows norm -> center -> norm to prevent sqrt(2)^L rank-1 mean collapse
    and keep rare tokens from hijacking the mean. Bakes once to static [V, D] / [D, V]."""
    def __init__(self, config, padded_vocab, encoder=None):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.padded_vocab = padded_vocab
        self.n_embd = config.n_embd
        self.tree_hid = config.comp_tree_hid
        self.mlp_hid = config.comp_mlp_hid
        self.comp_dropout = float(config.comp_dropout)
        self.wte_scale_max = float(config.comp_wte_scale_max)
        self.lm_scale_max = float(config.comp_lm_scale_max)
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rk = dist.get_rank() if dist.is_initialized() else 0
        self.shard_res = (ws > 1) and (padded_vocab % ws == 0)
        self.shard_world_size = ws if self.shard_res else 1
        self.shard_rank = rk if self.shard_res else 0
        self.res_rows = (padded_vocab // ws) if self.shard_res else padded_vocab
        self.tree_drop = nn.Dropout(self.comp_dropout) if self.comp_dropout > 0.0 else nn.Identity()

        if encoder is None:
            encoder = tiktoken.get_encoding("gpt2")
        n_leaves, leaf_tids, vid_to_topo, level_pairs = build_gpt2_bpe_tree(encoder)
        self.n_levels = len(level_pairs) + 1
        self.register_buffer("leaf_tids", leaf_tids, persistent=False)
        self.register_buffer("vid_to_topo", vid_to_topo, persistent=False)
        for idx, (lt, rt) in enumerate(level_pairs, start=1):
            self.register_buffer(f"left_{idx}", lt, persistent=False)
            self.register_buffer(f"right_{idx}", rt, persistent=False)
        valid_mask = torch.zeros(padded_vocab, 1, dtype=torch.float32)
        valid_mask[:config.vocab_size] = 1.0
        self.register_buffer("valid_mask", valid_mask, persistent=False)
        r0 = self.shard_rank * self.res_rows
        self.register_buffer("valid_mask_local", valid_mask[r0:r0 + self.res_rows].clone(), persistent=False)

        d = config.n_embd
        self.base_emb = nn.Parameter(torch.empty(n_leaves, d, dtype=torch.float32))
        self.merge_fc = nn.Linear(2 * d, self.tree_hid, bias=False)
        self.merge_proj = nn.Linear(self.tree_hid, d, bias=False)
        self.post_wte = nn.ModuleList([_CompBlock(d, self.mlp_hid, self.comp_dropout)])
        self.res_wte = nn.Parameter(torch.zeros(self.res_rows, d, dtype=torch.float32))
        self.wte_scale = nn.Parameter(torch.full((1, 1), min(0.03, self.wte_scale_max), dtype=torch.float32))
        self.post_lm = nn.ModuleList([_CompBlock(d, self.mlp_hid, self.comp_dropout)])
        self.res_lm = nn.Parameter(torch.zeros(self.res_rows, d, dtype=torch.float32))
        self.lm_scale = nn.Parameter(torch.full((1, 1), 0.01, dtype=torch.float32))

    @torch.no_grad()
    def init_weights(self):
        d = self.n_embd
        target_r = math.sqrt(d)
        torch.nn.init.normal_(self.base_emb, mean=0.0, std=1.0)
        self.base_emb.mul_(target_r / (self.base_emb.norm(dim=-1, keepdim=True) + 1e-8))
        s_fc = math.sqrt(3.0 / (2 * d))
        s_mp = 0.5 * math.sqrt(3.0 / self.tree_hid)
        torch.nn.init.uniform_(self.merge_fc.weight, -s_fc, s_fc)
        torch.nn.init.uniform_(self.merge_proj.weight, -s_mp, s_mp)
        s_in = math.sqrt(3.0 / d)
        s_out = 0.5 * math.sqrt(3.0 / self.mlp_hid)
        for blk in (*self.post_wte, *self.post_lm):
            torch.nn.init.uniform_(blk.c_fc.weight, -s_in, s_in)
            torch.nn.init.uniform_(blk.c_proj.weight, -s_out, s_out)
        self.res_wte.zero_()
        self.res_lm.zero_()
        self.wte_scale.fill_(min(0.03, self.wte_scale_max))
        self.lm_scale.fill_(0.01)

    @torch.no_grad()
    def project_constraints(self):
        target_r = math.sqrt(self.n_embd)
        self.base_emb.mul_(target_r / (self.base_emb.norm(dim=-1, keepdim=True) + 1e-8))
        self.wte_scale.clamp_(0.001, self.wte_scale_max)
        self.lm_scale.clamp_(0.001, self.lm_scale_max)

    def compose_tree(self):
        inv_sqrt2 = 0.7071067811865476
        tree_dtype = torch.bfloat16 if (self.base_emb.is_cuda and torch.is_autocast_enabled()) else torch.float32
        W_L, W_R = self.merge_fc.weight.chunk(2, dim=1)
        b0 = norm(self.base_emb.to(tree_dtype))
        b0 = norm(b0 - b0.float().mean(dim=0, keepdim=True).to(tree_dtype))
        E_cur = b0
        for d_lvl in range(1, self.n_levels):
            e_L = E_cur[getattr(self, f"left_{d_lvl}")]
            e_R = E_cur[getattr(self, f"right_{d_lvl}")]
            h = F.linear(e_L, W_L) + F.linear(e_R, W_R)
            delta = self.tree_drop(self.merge_proj(F.relu(h).square()))
            e_d = norm((e_L + e_R) * inv_sqrt2 + delta.to(tree_dtype))
            if e_d.size(0) >= 64:
                e_d = norm(e_d - e_d.float().mean(dim=0, keepdim=True).to(tree_dtype))
            E_cur = torch.cat([E_cur, e_d], dim=0)
        E_tree = E_cur[self.vid_to_topo]
        E_tree = norm(E_tree - E_tree.float().mean(dim=0, keepdim=True).to(tree_dtype))
        if self.padded_vocab > self.vocab_size:
            return F.pad(E_tree, (0, 0, 0, self.padded_vocab - self.vocab_size))
        return E_tree

    def run_post_local(self, E_local):
        h_wte = self.post_wte[0](E_local)
        h_lm = self.post_lm[0](E_local)
        return norm(h_wte.float()), norm(h_lm.float())

    def finalize_local_shards(self, h_wte, h_lm):
        target_dtype = torch.bfloat16 if h_wte.is_cuda else torch.float32
        ew_raw = norm(norm(h_wte.float()) * self.wte_scale.float() + self.res_wte.float())
        E_wte_local = (ew_raw * self.valid_mask_local).to(target_dtype)
        el_raw = norm(h_lm.float()) * self.lm_scale.float() + self.res_lm.float()
        E_lm_local = (el_raw * self.valid_mask_local).to(target_dtype)
        return E_wte_local, E_lm_local

    def forward(self):
        E_pad = self.compose_tree()
        if self.shard_res:
            r0 = self.shard_rank * self.res_rows
            h_wte, h_lm = self.run_post_local(E_pad[r0:r0 + self.res_rows])
            h_wte = _ShardedVocabCenter.apply(h_wte, self.valid_mask_local, self.vocab_size)
            h_lm = _ShardedVocabCenter.apply(h_lm, self.valid_mask_local, self.vocab_size)
            E_wte_local, E_lm_local = self.finalize_local_shards(h_wte, h_lm)
            E_wte = _RowShardAllGather.apply(E_wte_local)
            E_lm = _RowShardAllGather.apply(E_lm_local).t().contiguous()
            return E_wte, E_lm
        target_dtype = torch.bfloat16 if E_pad.is_cuda else torch.float32
        h_wte, h_lm = self.run_post_local(E_pad)
        mu_w = (h_wte * self.valid_mask).sum(dim=0, keepdim=True) / float(self.vocab_size)
        mu_l = (h_lm * self.valid_mask).sum(dim=0, keepdim=True) / float(self.vocab_size)
        h_wte = h_wte - mu_w * self.valid_mask
        h_lm = h_lm - mu_l * self.valid_mask
        E_wte_local, E_lm_local = self.finalize_local_shards(h_wte, h_lm)
        return E_wte_local.to(target_dtype), E_lm_local.t().contiguous().to(target_dtype)

    def matrix_params(self):
        return [
            self.merge_fc.weight, self.merge_proj.weight,
            self.post_wte[0].c_fc.weight, self.post_wte[0].c_proj.weight,
            self.post_lm[0].c_fc.weight, self.post_lm[0].c_proj.weight,
        ]


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.padded_vocab = padded_vocab
        if padded_vocab != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab}")
        tdict = {"h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)])}
        if not config.comp_bpe:
            tdict["wte"] = nn.Embedding(padded_vocab, config.n_embd)
        self.transformer = nn.ModuleDict(tdict)
        self.lm_head = None if config.comp_bpe else CastedLinearT(config.n_embd, padded_vocab)
        self.composer = GPT2TreeComposer(config, padded_vocab) if config.comp_bpe else None
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.ve_projs = nn.ModuleDict({str(i): nn.Linear(config.n_embd, kv_dim, bias=False) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # U-Net skip connections: encoder layer i → decoder layer (n_layer - 1 - i)
        self.encoder_layers = config.n_layer // 2
        self.skip_weights = nn.Parameter(torch.ones(self.encoder_layers))
        self.xsa_alphas = nn.Parameter(torch.zeros(config.n_layer, config.n_head))
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        if "wte" in self.transformer:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        if self.lm_head is not None:
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        if self.composer is not None:
            self.composer.init_weights()
        s = 3**0.5 * self.config.n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_gate.weight, -s, s)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        self.resid_lambdas.fill_(1.1)
        self.x0_lambdas.fill_(0.1)
        self.xsa_alphas.zero_()
        for proj in self.ve_projs.values():
            torch.nn.init.uniform_(proj.weight, -s, s)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
            torch.nn.init.zeros_(block.attn.attn_gate.weight)
        self.skip_weights.fill_(1.0)
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        if "wte" in self.transformer and self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary(self, seq_len, head_dim, base=10000):
        device = self.get_device()
        # Half-truncated RoPE: only rotate half the dims, leave the rest stationary
        half = head_dim // 4  # number of frequency pairs for the rotated half
        inv_freq = 1.0 / (base ** (torch.arange(0, half * 2, 2, dtype=torch.float32, device=device) / (half * 2)))
        # Pad with zeros for the stationary half
        inv_freq = torch.cat([inv_freq, torch.zeros(head_dim // 2 - half, dtype=torch.float32, device=device)])
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        long_w, short_w = config.sequence_len, config.sequence_len // 2
        char_to_w = {"L": (long_w, 0), "S": (short_w, 0)}
        sizes = [char_to_w[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        sizes[-1] = (long_w, 0)  # final layer always full context
        return sizes

    def get_device(self):
        return self.resid_lambdas.device

    def compose_tables(self):
        if self.composer is None:
            return None, None
        return self.composer()

    @torch.no_grad()
    def bake_embeddings(self):
        """Collapse the BPE-tree composer once into static (E_wte [V, D], E_lm [D, V]) tables."""
        return self.compose_tables()

    def project_composer_constraints(self):
        if self.composer is not None:
            self.composer.project_constraints()

    def sharded_param_names(self):
        if self.composer is None or not self.composer.shard_res:
            return set()
        return {"composer.res_wte", "composer.res_lm"}

    def backward_composed(self, E_wte, E_wte_leaf, E_lm, E_lm_leaf):
        srcs, grads = [], []
        if E_wte is not None and E_wte_leaf is not None and E_wte_leaf.grad is not None:
            srcs.append(E_wte); grads.append(E_wte_leaf.grad)
        if E_lm is not None and E_lm_leaf is not None and E_lm_leaf.grad is not None:
            srcs.append(E_lm); grads.append(E_lm_leaf.grad)
        if srcs:
            torch.autograd.backward(srcs, grads)

    def _xsa_enabled(self, layer_idx):
        if self.config.xsa_mode == "off":
            return False
        if self.config.xsa_mode == "first6":
            return layer_idx < min(6, self.config.n_layer)
        if self.config.xsa_mode == "all":
            return True
        raise ValueError(f"unknown xsa_mode: {self.config.xsa_mode}")

    def _avg_causal_attended_keys(self, window, seq_len):
        if window < 0 or window >= seq_len - 1:
            return (seq_len + 1) / 2
        max_keys = min(window + 1, seq_len)
        return max_keys - max_keys * (max_keys - 1) / (2 * seq_len)

    def estimate_flops(self, num_iterations=None):
        active_num_iterations = (
            self.config.num_iterations if num_iterations is None else num_iterations
        )
        if not 1 <= active_num_iterations <= self.config.num_iterations + 2:
            raise ValueError(
                f"num_iterations must be in [1, {self.config.num_iterations + 2}], "
                f"got {active_num_iterations}"
            )
        sharded_names = self.sharded_param_names()
        sharded_mult = self.composer.shard_world_size if self.composer is not None else 1
        nparams = sum(p.numel() * (sharded_mult if n in sharded_names else 1) for n, p in self.named_parameters())
        shared_recurrent_params = (
            sum(p.numel() for p in self.transformer.h.parameters())
            + sum(p.numel() for p in self.ve_projs.parameters())
        )
        # Exclude non-matmul params: embedding lookup + elementwise scalars
        wte_numel = self.transformer.wte.weight.numel() if "wte" in self.transformer else 0
        nparams_exclude = (wte_numel
                          + self.resid_lambdas.numel()
                          + self.x0_lambdas.numel()
                          + self.skip_weights.numel()
                          + self.xsa_alphas.numel())
        extra_nonshared_params = (
            nparams - nparams_exclude - shared_recurrent_params
        )
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Exact causal sliding-window attention FLOPs: 12 * h * q * E[keys attended per query]
        attn_flops = active_num_iterations * sum(12 * h * q * self._avg_causal_attended_keys(w[0], t) for w in self.window_sizes)
        effective_params = (
            extra_nonshared_params
            + active_num_iterations * shared_recurrent_params
        )
        return 6 * effective_params + attn_flops

    def setup_optimizer(self):
        ddp, rank, local_rank, world_size = get_dist_info()
        # Separate attn_gate params (small, Adam-optimized) from matrix params (Muon)
        attn_gate_params = [block.attn.attn_gate.weight for block in self.transformer.h]
        attn_gate_ids = {id(p) for p in attn_gate_params}
        all_h_params = list(self.transformer.h.parameters()) + list(self.ve_projs.parameters())
        matrix_params = [
            p
            for p in all_h_params
            if id(p) not in attn_gate_ids
        ]
        embed_params = list(self.transformer.wte.parameters()) if "wte" in self.transformer else []
        lm_head_params = list(self.lm_head.parameters()) if self.lm_head is not None else []
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        skip_params = [self.skip_weights]
        xsa_params = [self.xsa_alphas] if self.config.xsa_mode != "off" else []

        param_groups = []
        if lm_head_params:
            param_groups.append(dict(kind='adamw', params=lm_head_params, lr=UNEMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY))
        if embed_params:
            param_groups.append(dict(kind='adamw', params=embed_params, lr=EMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY))
        param_groups.extend([
            dict(kind='adamw', params=resid_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=SCALAR_LR, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=skip_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=attn_gate_params, lr=SCALAR_LR, betas=(0.9, 0.99), eps=1e-10, weight_decay=0.0),
        ])
        if xsa_params:
            param_groups.append(dict(kind='adamw', params=xsa_params, lr=SCALAR_LR,
                                     betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0))
        if self.composer is not None:
            comp_mats = self.composer.matrix_params()
            for shape in sorted({p.shape for p in comp_mats}):
                gp = [p for p in comp_mats if p.shape == shape]
                param_groups.append(dict(kind='muon', params=gp, lr=self.config.comp_lr * _lr_mult,
                                         momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=self.config.comp_wd))
            res_kind = 'adamw_local' if self.composer.shard_res else 'adamw'
            param_groups.extend([
                dict(kind='adamw', params=[self.composer.base_emb],
                     lr=self.config.comp_base_lr * _lr_mult, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
                dict(kind=res_kind, params=[self.composer.res_wte],
                     lr=EMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
                dict(kind='adamw', params=[self.composer.wte_scale],
                     lr=0.005 * _lr_mult, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
                dict(kind=res_kind, params=[self.composer.res_lm],
                     lr=UNEMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
                dict(kind='adamw', params=[self.composer.lm_scale],
                     lr=0.005 * _lr_mult, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            ])
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(kind='muon', params=group_params, lr=MATRIX_LR,
                                     momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=WEIGHT_DECAY))

        optimizer = DistMuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _run_network_once(self, x, x0, cos_sin):
        skip_connections = []
        for i, block in enumerate(self.transformer.h):
            if i >= self.encoder_layers and skip_connections:
                skip = skip_connections.pop()
                x = x + self.skip_weights[i - self.encoder_layers] * skip

            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            xsa_alpha = self.xsa_alphas[i] if self._xsa_enabled(i) else None
            x = block(x, ve, cos_sin, self.window_sizes[i], xsa_alpha=xsa_alpha)
            if i < self.encoder_layers:
                skip_connections.append(x)

        return x

    def _mtp_loss(self, x, targets, mtp_weights, lm_head_weight=None):
        """Fused softcapped cross-entropy with multi-token prediction.

        a SINGLE lm_head produces one set of logits per position,
        scored against targets[t], targets[t+1], ... targets[t+k-1] with weights
        `mtp_weights` (no separate prediction heads). The CUDA kernel computes the
        logits internally via an fp8 matmul, so the lm_head weight is passed transposed
        to (n_embd, vocab) -- the layout the kernel expects.
        """
        x_flat = x.reshape(-1, x.size(-1)).contiguous()
        w = lm_head_weight if lm_head_weight is not None else self.lm_head.weight
        assert w.size(1) == CE_KERNEL_VOCAB_SIZE, (
            f"lm_head vocab {w.size(1)} != fused kernel VOCAB_SIZE {CE_KERNEL_VOCAB_SIZE}")
        return FusedSoftcappedCrossEntropy.apply(
            x_flat, targets.reshape(-1), mtp_weights, w,
            MTP_X_S, MTP_W_S, MTP_GRAD_S, 1.0)

    def forward(
        self,
        idx,
        targets=None,
        loss_reduction='mean',
        num_iterations=None,
        mtp_weights=None,
        wte_weight=None,
        lm_head_weight=None,
    ):
        B, T = idx.size()
        active_num_iterations = (
            self.config.num_iterations if num_iterations is None else num_iterations
        )
        if not 1 <= active_num_iterations <= self.config.num_iterations + 2:
            raise ValueError(
                f"num_iterations must be in [1, {self.config.num_iterations + 2}], "
                f"got {active_num_iterations}"
            )

        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = norm(F.embedding(idx, wte_weight) if wte_weight is not None else self.transformer.wte(idx))
        x_emb = x  # original embedded input, used as the recurrent re-injection anchor
        grad_start_iteration = 0
        if self.training:
            backprop_iterations = min(TRAIN_BACKPROP_ITERATIONS, active_num_iterations)
            grad_start_iteration = active_num_iterations - backprop_iterations
        for iteration in range(active_num_iterations):
            # Re-inject the original token embedding (not the drifting recurrent
            # state) as the per-layer x0 anchor + value-embedding source each pass.
            if self.training and iteration < grad_start_iteration:
                with torch.no_grad():
                    x = self._run_network_once(x, x_emb, cos_sin)
                    x = norm(x)
                x = x.detach()
            else:
                x = self._run_network_once(x, x_emb, cos_sin)
                x = norm(x)
        x = norm(x)
        if targets is not None:
            # MTP training path: single lm_head, shifted targets, fused fp8 softcapped CE.
            # Eval (mtp_weights=None / model.eval()) keeps the plain bf16 path below so
            # validation loss/bpb stay on the true next-token objective.
            if self.training and mtp_weights is not None:
                return self._mtp_loss(x, targets, mtp_weights, lm_head_weight=lm_head_weight)
            logits = (x @ lm_head_weight.type_as(x) if lm_head_weight is not None else self.lm_head(x))[..., :self.config.vocab_size].float()
            logits = 15 * torch.tanh(logits / 15)  # softcap
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
        logits = (x @ lm_head_weight.type_as(x) if lm_head_weight is not None else self.lm_head(x))[..., :self.config.vocab_size].float()
        logits = 15 * torch.tanh(logits / 15)  # softcap
        return logits

# =============================================================================
# Optimizer: MuonAdamW (Muon for matrices, AdamW for embeddings/scalars)
# =============================================================================

# Polar Express coefficients for orthogonalization
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    p.add_(exp_avg / ((exp_avg_sq / bias2).sqrt() + eps_t), alpha=-(lr_t / bias1))

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, active_mask, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    active = active_mask.to(stacked_grads.dtype)
    momentum_update = (1 - momentum) * active
    momentum_buffer.mul_(1 - momentum_update).add_(stacked_grads * momentum_update)
    g = stacked_grads.lerp(momentum_buffer, momentum) * active
    # Polar Express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_update = (1 - beta2) * active.to(second_momentum_buffer.dtype)
    second_momentum_buffer.mul_(1 - second_momentum_update).add_(
        v_mean.to(dtype=second_momentum_buffer.dtype) * second_momentum_update
    )
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_((lr * g + lr * wd * stacked_params * mask) * active)


class DistMuonAdamW(torch.optim.Optimizer):
    """Distributed MuonAdamW with ZeRO-2 style sharding."""
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0)
        self._adamw_lr_t = torch.tensor(0.0)
        self._adamw_beta1_t = torch.tensor(0.0)
        self._adamw_beta2_t = torch.tensor(0.0)
        self._adamw_eps_t = torch.tensor(0.0)
        self._adamw_wd_t = torch.tensor(0.0)
        self._muon_momentum_t = torch.tensor(0.0)
        self._muon_lr_t = torch.tensor(0.0)
        self._muon_wd_t = torch.tensor(0.0)
        self._muon_beta2_t = torch.tensor(0.0)

    def _reduce_adamw(self, group, world_size):
        infos = {}
        for p in group['params']:
            grad = p.grad
            if grad is None:
                continue
            if p.numel() < 1024 or grad.shape[0] % world_size != 0:
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=infos)

    def _reduce_muon(self, group, world_size):
        params = group['params']
        chunk_size = (len(params) + world_size - 1) // world_size
        padded = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        stacked_grads = torch.empty(padded, *shape, dtype=dtype, device=device)
        active_mask = torch.zeros(
            (padded,) + (1,) * len(shape), dtype=torch.bool, device=device
        )
        for i, p in enumerate(params):
            if p.grad is None:
                stacked_grads[i].zero_()
            else:
                stacked_grads[i].copy_(p.grad)
                active_mask[i].fill_(True)
        if len(params) < padded:
            stacked_grads[len(params):].zero_()
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(
            future=future,
            grad_chunk=grad_chunk,
            stacked_grads=stacked_grads,
            active_mask=active_mask,
            chunk_size=chunk_size,
        )

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        for p, pinfo in info['param_infos'].items():
            pinfo['future'].wait()
            state = self.state[p]
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p_slice, pinfo['grad_slice'], state['exp_avg'], state['exp_avg_sq'],
                           self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                           self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group, info, gather_list, rank):
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(s, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        updated = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            owned = torch.stack([params[start_idx + i] for i in range(num_owned)])
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(info['grad_chunk'][:num_owned], owned,
                          state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                          self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                          info["active_mask"][start_idx:start_idx + num_owned],
                          group["ns_steps"], red_dim)
            updated[:num_owned].copy_(owned)
        if num_owned < chunk_size:
            updated[num_owned:].zero_()
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _reduce_adamw_local(self, group, world_size):
        return dict(param_infos={p: p.grad for p in group['params'] if p.grad is not None})

    def _compute_adamw_local(self, group, info, world_size):
        inv_ws = 1.0 / world_size
        for p, grad in info['param_infos'].items():
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            if world_size > 1:
                grad = grad * inv_ws
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                           self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                           self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    @torch.no_grad()
    def step(self):
        rank, world_size = dist.get_rank(), dist.get_world_size()
        reduce_infos = []
        for group in self.param_groups:
            if group['kind'] == 'adamw': reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'adamw_local': reduce_infos.append(self._reduce_adamw_local(group, world_size))
            elif group['kind'] == 'muon': reduce_infos.append(self._reduce_muon(group, world_size))
        gather_list = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw': self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'adamw_local': self._compute_adamw_local(group, info, world_size)
            elif group['kind'] == 'muon': self._compute_muon(group, info, gather_list, rank)
        for info in gather_list:
            info["future"].wait()
            if info.get("params") is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))


def gather_full_state_dict(orig_model, master_process):
    """Collect full unsharded FP32 CPU state dict on rank 0 (collective across ranks if sharded)."""
    sharded_names = orig_model.sharded_param_names()
    use_ddp = dist.is_initialized() and dist.get_world_size() > 1
    ws = dist.get_world_size() if use_ddp else 1
    state = {}
    for n, p in orig_model.named_parameters():
        if n in sharded_names and use_ddp:
            local = p.data.contiguous()
            full = torch.empty((ws * local.size(0), *local.shape[1:]), dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(full, local)
            if master_process:
                state[n] = full.detach().float().cpu().clone()
        elif master_process:
            state[n] = p.data.detach().float().cpu().clone()
    return state


def load_and_broadcast_state_dict(orig_model, merged, master_process, ddp, device):
    """Load merged full state dict from rank 0 and broadcast/scatter to all ranks."""
    sharded_names = orig_model.sharded_param_names()
    ws = dist.get_world_size() if ddp else 1
    rk = dist.get_rank() if ddp else 0
    with torch.no_grad():
        for name, p in orig_model.named_parameters():
            if name in sharded_names and ddp and ws > 1:
                chunk = p.size(0)
                if master_process and merged is not None and name in merged:
                    full = merged[name].to(device, p.dtype).contiguous()
                else:
                    full = torch.empty((ws * chunk, *p.shape[1:]), dtype=p.dtype, device=device)
                dist.broadcast(full, src=0)
                p.copy_(full[rk * chunk:(rk + 1) * chunk])
            else:
                if master_process and merged is not None and name in merged:
                    p.copy_(merged[name].to(p.device, p.dtype))
                if ddp:
                    dist.broadcast(p.data, src=0)
# =============================================================================
# Dataloader: BOS-aligned best-fit packing
# =============================================================================

class DataLoader:
    """Loads flat tokens + chunks into batches.

    doc_shuffle=False: applies the stored default sequence permutation (bitwise match
    with the old chunked pipeline), shuffles batch order each epoch.
    doc_shuffle=True: reshuffles documents each epoch, re-chunks, re-shuffles sequences.
    """

    def __init__(self, filepath, B, T, device="cuda", *, doc_shuffle=False):
        data = torch.load(filepath, weights_only=True)
        all_tokens = data["tokens"].long()
        raw_doc_starts = data["doc_starts"].long()
        bos_id = int(data["bos_id"])
        assert bos_id == BOS_ID, f"data bos_id {bos_id} != expected {BOS_ID}"

        doc_ends = torch.cat([raw_doc_starts[1:], torch.tensor([all_tokens.numel()])])
        self.doc_tokens = [all_tokens[s:e] for s, e in zip(raw_doc_starts.tolist(), doc_ends.tolist())]
        self.default_shuffle_seed = data["seq_shuffle_seed"]

        _, rank, _, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.B = B
        self.T = T
        self.seq_size = T + 1
        self.doc_shuffle = doc_shuffle
        self.epoch = 1
        self._build_batches()

    def _build_batches(self):
        tokens = torch.cat(self.doc_tokens)
        num_seqs = len(tokens) // self.seq_size
        all_seqs = tokens[:num_seqs * self.seq_size].view(num_seqs, self.seq_size)
        if self.doc_shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + 1000)
            all_seqs = all_seqs[torch.randperm(num_seqs, generator=g)]
        else:   # Use dataset-stored permutation seed for backwards compatibility.
            perm = np.random.RandomState(self.default_shuffle_seed).permutation(num_seqs)
            all_seqs = all_seqs[torch.from_numpy(perm)]
        seqs_per_step = self.B * self.world_size
        num_steps = len(all_seqs) // seqs_per_step
        usable = num_steps * seqs_per_step
        all_seqs = all_seqs[:usable].view(num_steps, self.world_size, self.B, self.seq_size)
        self.rank_data = all_seqs[:, self.rank].contiguous()
        self.num_steps = num_steps
        self.total_tokens = usable * self.T
        self.pos = 0

    def __iter__(self):
        return self

    def _next_epoch(self):
        self.epoch += 1
        print0(f"Starting epoch {self.epoch}")
        if self.doc_shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            perm = torch.randperm(len(self.doc_tokens), generator=g)
            self.doc_tokens = [self.doc_tokens[i] for i in perm.tolist()]
            self._build_batches()
        else:
            self.pos = 0
            g = torch.Generator()
            g.manual_seed(self.epoch)
            self.rank_data = self.rank_data[torch.randperm(self.num_steps, generator=g)]

    def __next__(self):
        if self.pos >= self.num_steps:
            self._next_epoch()
        batch = self.rank_data[self.pos].to(self.device, non_blocking=True)
        self.pos += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), self.epoch

# =============================================================================
# Loss evaluation
# =============================================================================

@torch.no_grad()
def evaluate_bpb(
    model,
    batches,
    steps,
    token_bytes,
    num_iterations=None,
):
    """Compute bits per byte and mean cross-entropy loss on a set of batches."""
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    total_loss = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_tokens = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    base = getattr(model, "_orig_mod", model)
    wte_w, lm_w = base.compose_tables() if getattr(base, "composer", None) is not None else (None, None)
    model_kwargs = {"num_iterations": num_iterations}
    if wte_w is not None:
        model_kwargs["wte_weight"] = wte_w
    if lm_w is not None:
        model_kwargs["lm_head_weight"] = lm_w
    for _ in range(steps):
        x, y, _ = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none', **model_kwargs).view(-1)
        y = y.view(-1)
        mask = y != -1
        total_loss += loss2d[mask].sum()
        total_tokens += mask.sum()
        num_bytes2d = token_bytes[y]
        total_nats += (loss2d * (num_bytes2d > 0)).sum()
        total_bytes += num_bytes2d.sum()
    if dist.is_initialized():
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
    total_nats, total_bytes = total_nats.item(), total_bytes.item()
    total_loss, total_tokens = total_loss.item(), total_tokens.item()
    bpb = total_nats / (math.log(2) * total_bytes) if total_bytes > 0 else float('inf')
    loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return bpb, loss


def precompile_iteration_stages(model, x, y, mtp_weights, train_iteration_counts, eval_iteration_counts=None):
    train_iteration_counts = tuple(dict.fromkeys(train_iteration_counts))
    if eval_iteration_counts is None:
        eval_iteration_counts = train_iteration_counts
    else:
        eval_iteration_counts = tuple(dict.fromkeys(eval_iteration_counts))
    if not train_iteration_counts and not eval_iteration_counts:
        return
    print0(
        "Precompiling recurrent iteration stages: "
        f"train={train_iteration_counts}, eval={eval_iteration_counts}"
    )
    was_training = model.training
    base = getattr(model, "_orig_mod", model)
    has_comp = getattr(base, "composer", None) is not None
    # Train precompile passes mirror the real training call: fused fp8 MTP path, so the
    # warmed-up graph for each iteration count matches step 1 and avoids a recompile.
    for count in train_iteration_counts:
        print0(f"  precompile train {count}x", flush=True)
        model.train()
        model.zero_grad(set_to_none=True)
        with autocast_ctx:
            if has_comp:
                ew, el = base.compose_tables()
                ew_l = ew.detach().requires_grad_(True)
                el_l = el.detach().requires_grad_(True)
                loss = model(x, y, num_iterations=count, mtp_weights=mtp_weights,
                             wte_weight=ew_l, lm_head_weight=el_l).mean()
            else:
                loss = model(x, y, num_iterations=count, mtp_weights=mtp_weights).mean()
        loss.backward()
        if has_comp:
            base.backward_composed(ew, ew_l, el, el_l)
        model.zero_grad(set_to_none=True)

    # Eval precompile passes stay MTP-free (plain bf16 next-token), matching real eval.
    for count in eval_iteration_counts:
        print0(f"  precompile eval {count}x", flush=True)
        model.eval()
        with torch.no_grad():
            with autocast_ctx:
                if has_comp:
                    ew, el = base.compose_tables()
                    model(x, y, loss_reduction='none', num_iterations=count,
                          wte_weight=ew, lm_head_weight=el)
                else:
                    model(x, y, loss_reduction='none', num_iterations=count)
        synchronize()
    print0("  precompile done", flush=True)
    model.train(was_training)
    model.zero_grad(set_to_none=True)


# =============================================================================
# Training
# =============================================================================

# Compute init
ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
master_process = ddp_rank == 0
torch.manual_seed(args.seed)

if ddp and torch.cuda.is_available():
    device = torch.device("cuda", ddp_local_rank)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed(args.seed)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

device_type = device.type
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# GPU info for MFU
gpu_peak_flops = float('inf')
if device_type == "cuda":
    gpu_name = torch.cuda.get_device_name(0).lower()
    if "h100" in gpu_name: gpu_peak_flops = 989e12
    elif "a100" in gpu_name: gpu_peak_flops = 312e12
    elif "4090" in gpu_name: gpu_peak_flops = 165.2e12

# FA3 status
if _fa3 is not None:
    print0("Using Flash Attention 3 (Hopper GPU detected)")
else:
    print0("Using PyTorch SDPA fallback (no FA3)")

# Run / logging paths
run_name, run_dir = resolve_run_dir(args.run_name)
if dist.is_initialized():
    shared = [run_name]
    dist.broadcast_object_list(shared, src=0)
    run_name = shared[0]
    run_dir = os.path.join(RUNS_DIR, run_name)
checkpoints_dir = os.path.join(run_dir, "checkpoints")
artifact_model_path = os.path.join(run_dir, "model.pt")
terminal_log_path = os.path.join(run_dir, "terminal.log")
stdout_orig = sys.stdout
stderr_orig = sys.stderr
artifacts_log_f = None
result_path = os.path.join(run_dir, "result.json")
os.makedirs(run_dir, exist_ok=True)
if master_process:
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "wandb"), exist_ok=True)
    shutil.copy2(__file__, os.path.join(run_dir, "train.py"))
if dist.is_initialized():
    dist.barrier()
artifacts_log_f = open(terminal_log_path, "a", encoding="utf-8", buffering=1)
sys.stdout = TeeStream(sys.stdout, artifacts_log_f)
sys.stderr = TeeStream(sys.stderr, artifacts_log_f)

# wandb
_wandb_kwargs = {"project": "slowrun", "name": run_name}
if args.wandb_group:
    _wandb_kwargs["group"] = args.wandb_group
_wandb_kwargs["dir"] = os.path.join(run_dir, "wandb")
wandb_run = DummyWandb() if not master_process else wandb.init(**_wandb_kwargs)
if master_process:
    wandb_run.log_code(".")

# Print hyperparameters
print0(f"--- Hyperparameters ---")
print0(f"  n_layer={DEPTH}, n_embd={N_EMBD}, n_head={N_HEAD}, head_dim={HEAD_DIM}")
print0(f"  seq_len={MAX_SEQ_LEN}, window_pattern={WINDOW_PATTERN}")
print0(f"  total_batch_size={TOTAL_BATCH_SIZE}, device_batch_size={args.device_batch_size}")
print0(f"  matrix_lr={MATRIX_LR}, scalar_lr={SCALAR_LR}, embedding_lr={EMBEDDING_LR}, unembedding_lr={UNEMBEDDING_LR}")
print0(f"  weight_decay={WEIGHT_DECAY}, adam_betas={ADAM_BETAS}")
print0(f"  wd_schedule=hold {args.weight_decay} -> mid {args.wd_mid} -> end {args.wd_end}")
print0(
    f"  warmup_ratio={WARMUP_RATIO}, warmdown_ratio={WARMDOWN_RATIO}, "
    f"final_lr_frac={FINAL_LR_FRAC}"
)
print0(f"  num_epochs={args.num_epochs}, patience={args.patience}")
print0(f"  max_num_iterations={NUM_ITERATIONS}")
print0(f"  train_backprop_iterations={TRAIN_BACKPROP_ITERATIONS}")
print0(
    f"  iteration_schedule={args.iteration_schedule} "
    f"({format_iteration_schedule(ITERATION_SCHEDULE)}), "
    f"transition_ratio={ITERATION_TRANSITION_RATIO:.3f}, "
    f"avg_layer_passes={DEPTH * ITERATION_SCHEDULE.avg_iterations:.3f}"
)
print0(f"  dropout={args.dropout}")
print0(f"  doc_shuffle={not args.no_doc_shuffle}")
print0(f"  max_train_steps={args.max_train_steps}, xsa_mode={args.xsa_mode}")
print0(f"  mtp_predict={args.mtp_predict}, mtp_anneal_frac={args.mtp_anneal_frac}")
print0(f"  comp_bpe={not args.no_comp_bpe} (tree_hid={args.comp_tree_hid}, mlp_hid={args.comp_mlp_hid}, lr={args.comp_lr}, base_lr={args.comp_base_lr}, wd={args.comp_wd}, drop={args.comp_dropout}, wte_scale<={args.comp_wte_scale_max}, lm_scale<={args.comp_lm_scale_max})")
print0(f"  run={run_name}")
print0(f"  run_dir={run_dir}")
print0(f"-----------------------")

# Load GPT-2 tokenizer and compute token_bytes for BPB evaluation
encoder = tiktoken.get_encoding("gpt2")
vocab_size = encoder.n_vocab  # 50257
print0(f"Vocab size: {vocab_size:,}")

eot_id = encoder._special_tokens['<|endoftext|>']
token_bytes_list = []
for i in range(vocab_size):
    if i == eot_id:
        token_bytes_list.append(0)
    else:
        token_bytes_list.append(len(encoder.decode_single_token_bytes(i)))
token_bytes = torch.tensor(token_bytes_list, dtype=torch.int32, device=device)

# Build model
config = GPTConfig(
    vocab_size=vocab_size,
    dropout=args.dropout,
    device_batch_size=args.device_batch_size,
    xsa_mode=args.xsa_mode,
    num_iterations=NUM_ITERATIONS,
    comp_bpe=not args.no_comp_bpe,
    comp_tree_hid=args.comp_tree_hid,
    comp_mlp_hid=args.comp_mlp_hid,
    comp_lr=args.comp_lr,
    comp_base_lr=args.comp_base_lr,
    comp_wd=args.comp_wd,
    comp_dropout=args.comp_dropout,
    comp_wte_scale_max=args.comp_wte_scale_max,
    comp_lm_scale_max=args.comp_lm_scale_max,
)
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
if model.composer is not None:
    # Rebuild non-persistent BPE tree buffers on device (to_empty leaves buffers uninitialized)
    _nl, _ltids, _v2t, _pairs = build_gpt2_bpe_tree(encoder)
    model.composer.leaf_tids = _ltids.to(device)
    model.composer.vid_to_topo = _v2t.to(device)
    for _idx, (_lt, _rt) in enumerate(_pairs, start=1):
        setattr(model.composer, f"left_{_idx}", _lt.to(device))
        setattr(model.composer, f"right_{_idx}", _rt.to(device))
    _vm = torch.zeros(model.padded_vocab, 1, dtype=torch.float32, device=device)
    _vm[:vocab_size] = 1.0
    model.composer.valid_mask = _vm
    _r0 = model.composer.shard_rank * model.composer.res_rows
    model.composer.valid_mask_local = _vm[_r0:_r0 + model.composer.res_rows].contiguous()
model.init_weights()

# The fused fp8 MTP kernel has a compile-time-fixed vocab; the padded model vocab must match.
assert model.padded_vocab == CE_KERNEL_VOCAB_SIZE, (
    f"padded vocab {model.padded_vocab} != fused kernel VOCAB_SIZE {CE_KERNEL_VOCAB_SIZE}; "
    "the MTP CUDA kernel requires these to match")

_sharded_names = model.sharded_param_names()
_sharded_mult = model.composer.shard_world_size if model.composer is not None else 1
param_counts = sum(p.numel() * (_sharded_mult if n in _sharded_names else 1) for n, p in model.named_parameters())
transformer_params = sum(p.numel() for p in model.transformer.h.parameters())
ve_params = sum(p.numel() for p in model.ve_projs.parameters())
lm_head_params = sum(p.numel() for p in model.lm_head.parameters()) if model.lm_head is not None else 0
comp_params = sum(p.numel() * (_sharded_mult if f"composer.{n}" in _sharded_names else 1) for n, p in model.composer.named_parameters()) if model.composer is not None else 0
other_params = param_counts - transformer_params - ve_params - lm_head_params - comp_params
max_flops_per_token = model.estimate_flops(NUM_ITERATIONS)
scheduled_iteration_counts = iteration_schedule_counts(ITERATION_SCHEDULE)
schedule_flops_per_token = {
    iteration_count: model.estimate_flops(iteration_count)
    for iteration_count in scheduled_iteration_counts
}
avg_flops_per_token = sum(
    (stage.end_frac - stage.start_frac)
    * schedule_flops_per_token[stage.iterations]
    for stage in ITERATION_SCHEDULE.stages
)
print0(f"Parameters: {param_counts:,} (transformer: {transformer_params:,}, value_embeds: {ve_params:,}, lm_head: {lm_head_params:,}, composer: {comp_params:,}, other: {other_params:,})")
print0(f"FLOPs per token at max iterations: {max_flops_per_token:e}")
print0(f"Average scheduled FLOPs per token: {avg_flops_per_token:e}")

# Compile
orig_model = model
if orig_model.composer is not None:
    orig_model.composer.compose_tree = torch.compile(orig_model.composer.compose_tree, dynamic=False)
    if orig_model.composer.shard_res:
        orig_model.composer.run_post_local = torch.compile(orig_model.composer.run_post_local, dynamic=False)
        orig_model.composer.finalize_local_shards = torch.compile(orig_model.composer.finalize_local_shards, dynamic=False)
model = torch.compile(model, dynamic=False)

# Optimizer
optimizer = model.setup_optimizer()

# ---- every-step meta-gradient step ----
MG = args.mg_every > 0
mg_params, mg_owned = [], []   # plastic matrices; indices of the ones this rank owns in the Muon step
if MG:
    owned_ids = set()
    for g in optimizer.param_groups:
        if g.get("kind") == "muon":   # Muon updates params[rank*chunk:(rank+1)*chunk] on this rank and all-gathers the rest
            chunk = (len(g["params"]) + ddp_world_size - 1) // ddp_world_size
            owned_ids.update(id(p) for p in g["params"][ddp_rank * chunk:(ddp_rank + 1) * chunk])
    muon_ids = {id(p) for g in optimizer.param_groups if g.get("kind") == "muon" for p in g["params"]}
    for name, p in orig_model.named_parameters():
        if id(p) in muon_ids and (args.mg_plastic == "matrix_all" or ".mlp." in name):
            mg_params.append(p)
            if id(p) in owned_ids:
                mg_owned.append(len(mg_params) - 1)
    print0(f"[mg] every {args.mg_every} steps, step norm {args.mg_step_norm} ({args.mg_step_schedule}), "
           f"{len(mg_params)} plastic matrices, {sum(p.numel() for p in mg_params):,} parameters; "
           f"rank {ddp_rank} restores {len(mg_owned)} of them")
mg_owned_params = [mg_params[i] for i in mg_owned]

@torch.no_grad()
def mg_temporary_step(step):
    """theta_P <- theta_P - eta * g_P / ||g_P|| with g the gradient of the first half-batch on this rank.
    Returns (scaled gradient of the owned matrices, alpha) so the caller can undo the step: the Muon
    step overwrites every matrix this rank does not own with the owner's all-gathered copy, so only
    the owned matrices need restoring."""
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in mg_params]
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).clamp_min(1e-12)
    eta = args.mg_step_norm * (get_lr_multiplier(step) if args.mg_step_schedule == "lr" else 1.0)
    alpha = -eta / float(norm)
    kept = [grads[i].clone() for i in mg_owned]
    torch._foreach_add_(mg_params, grads, alpha=alpha)
    return kept, alpha

# Dataloaders
_train_path = args.input_bin if args.input_bin else os.path.join(DATA_DIR, "fineweb_train.pt")
_val_path = args.input_val_bin if args.input_val_bin else os.path.join(DATA_DIR, "fineweb_val.pt")
train_loader = DataLoader(_train_path, args.device_batch_size, MAX_SEQ_LEN, device=device, doc_shuffle=not args.no_doc_shuffle)
build_val_loader = lambda: DataLoader(_val_path, args.device_batch_size, MAX_SEQ_LEN, device=device)
TOKENS_PER_EPOCH = train_loader.total_tokens
x, y, current_epoch = next(train_loader)

# Training config
tokens_per_fwdbwd = args.device_batch_size * MAX_SEQ_LEN * ddp_world_size
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd
num_train_steps = round(TOKENS_PER_EPOCH * args.num_epochs / TOTAL_BATCH_SIZE)  # estimate for LR schedule
target_iterations = args.max_train_steps if args.max_train_steps > 0 else num_train_steps
steps_per_epoch = num_train_steps / args.num_epochs
# Convert epoch boundaries to steps (must happen after num_train_steps is known)
wd_phase1_end_step = round(args.wd_phase1_epoch / args.num_epochs * num_train_steps)
wd_phase2_end_step = round(args.wd_phase2_epoch / args.num_epochs * num_train_steps)
print0(f"Batch size: {TOTAL_BATCH_SIZE:,} tokens, grad accum: {grad_accum_steps} steps")
print0(f"Training for {args.num_epochs} epoch(s) (~{num_train_steps} steps estimated)")
if args.max_train_steps > 0:
    print0(f"Stopping after max_train_steps={args.max_train_steps:,}")
print0(f"Recurrent iteration schedule: {format_iteration_schedule(ITERATION_SCHEDULE)}")
for stage in ITERATION_SCHEDULE.stages:
    print0(
        f"  {stage.start_frac:.3f}-{stage.end_frac:.3f} "
        f"(~steps {round(stage.start_frac * num_train_steps)}-"
        f"{round(stage.end_frac * num_train_steps)}): {stage.iterations} iteration(s)"
    )
print0(f"Eval set: {EVAL_TOKENS:,} tokens")


def get_lr_multiplier(it):
    warmup = round(WARMUP_RATIO * num_train_steps)
    warmdown = round(WARMDOWN_RATIO * num_train_steps)
    if warmup > 0 and it < warmup: return (it + 1) / warmup
    elif warmdown <= 0 or it <= num_train_steps - warmdown: return 1.0
    else:
        progress = (num_train_steps - it) / warmdown
        return progress + (1 - progress) * FINAL_LR_FRAC

def get_muon_momentum(it):
    return (1 - min(it / 300, 1)) * 0.85 + min(it / 300, 1) * 0.95

def get_mtp_weights(it):
    """Per-offset MTP loss weights at optimizer step `it`.

    Offset 0 (the real next token) is always weight 1.0. Extra offsets start at
    MTP_START_WEIGHTS and decay linearly to zero over staggered sub-windows of
    [0, mtp_anneal_frac]; the furthest-ahead offset dies first, so training ends as
    plain next-token prediction. Length stays fixed (= mtp_predict) so the fused
    kernel's grid and the compiled graph never need to change shape."""
    n = max(1, min(args.mtp_predict, len(MTP_START_WEIGHTS)))
    w = [1.0]
    if n > 1:
        f = min(1.0, it / max(1, num_train_steps))
        A = args.mtp_anneal_frac
        for k in range(1, n):
            seg_start = (n - 1 - k) / (n - 1) * A
            seg_end = (n - k) / (n - 1) * A
            if f <= seg_start:
                frac = 1.0
            elif f >= seg_end:
                frac = 0.0
            else:
                frac = 1.0 - (f - seg_start) / (seg_end - seg_start)
            w.append(MTP_START_WEIGHTS[k] * frac)
    return torch.tensor(w, device=device, dtype=torch.float32)

# Training loop
step = 0
min_val_bpb = float("inf")
min_val_loss = float("inf")
epochs_without_improvement = 0
smooth_train_loss = 0
total_training_time = 0
eval_steps = EVAL_TOKENS // (args.device_batch_size * MAX_SEQ_LEN * ddp_world_size)
param_ema_beta = args.ema_decay_per_epoch ** (args.update_ema_every / steps_per_epoch) if args.update_ema_every > 0 else 0
ema_params = [torch.zeros_like(p) for p in model.parameters()] if args.update_ema_every > 0 else None

wall_clock_start = time.time()
_swa_start_step = (num_train_steps - args.swa_last_epochs * steps_per_epoch) if args.swa_last_epochs > 0 else -1
late_ckpt_paths = []
def get_eval_iterations(active_iterations):
    return active_iterations


active_num_iterations = get_scheduled_iterations(
    ITERATION_SCHEDULE, step, num_train_steps
)
active_expected_num_iterations = get_expected_scheduled_iterations(
    ITERATION_SCHEDULE, step, num_train_steps
)
precompile_eval_iteration_counts = tuple(
    dict.fromkeys(get_eval_iterations(count) for count in scheduled_iteration_counts)
)
precompile_iteration_stages(
    model,
    x,
    y,
    get_mtp_weights(step),
    scheduled_iteration_counts,
    precompile_eval_iteration_counts,
)
if MG:
    # the step runs two half-batch passes per step; warm that shape for every recurrence stage
    # too, otherwise the 1x->2x transition recompiles inside the timed region
    _h = x.size(0) // 2
    precompile_iteration_stages(model, x[:_h], y[:_h], get_mtp_weights(step), scheduled_iteration_counts, ())

# Initial val evaluation
model.eval()
val_loader = build_val_loader()
eval_num_iterations = get_eval_iterations(active_num_iterations)
with autocast_ctx:
    val_bpb, val_loss = evaluate_bpb(
        model, val_loader, eval_steps, token_bytes, num_iterations=eval_num_iterations
    )
print0(
    f"Step {step:05d} | Val BPB: {val_bpb:.6f} | Val Loss: {val_loss:.6f} "
    f"| eval iters: {eval_num_iterations} | train iters: {active_num_iterations}"
)
wandb_run.log({
    "step": step,
    "val/bpb": val_bpb,
    "val/loss": val_loss,
    "val/num_iterations": eval_num_iterations,
    "val/train_num_iterations": active_num_iterations,
    "val/train_expected_num_iterations": active_expected_num_iterations,
    "val/train_expected_effective_layers": DEPTH * active_expected_num_iterations,
    "val/train_actual_effective_layers": DEPTH * active_num_iterations,
})
if eval_num_iterations == NUM_ITERATIONS:
    min_val_bpb = val_bpb
    min_val_loss = val_loss
model.train()

while current_epoch <= args.num_epochs:
    next_num_iterations = get_scheduled_iterations(
        ITERATION_SCHEDULE, step, num_train_steps
    )
    next_expected_num_iterations = get_expected_scheduled_iterations(
        ITERATION_SCHEDULE, step, num_train_steps
    )
    if next_num_iterations != active_num_iterations:
        active_num_iterations = next_num_iterations
        active_expected_num_iterations = next_expected_num_iterations
        print0(
            f"\n=== Recurrent iterations -> {active_num_iterations} "
            f"at step {step} ({100 * step / num_train_steps:.2f}%, "
            f"epoch {current_epoch}) ==="
        )

    # Training step
    synchronize()
    t0 = time.time()
    mtp_w = get_mtp_weights(step)  # same weights across the grad-accum micro-steps
    has_comp = orig_model.composer is not None
    if MG and step % args.mg_every == 0 and grad_accum_steps == 1:
        # split pairing on the device batch: first half adapts, second half is evaluated at the
        # adapted point; the optimizer receives the ordinary full-batch mean gradient
        if has_comp:
            with autocast_ctx:
                E_wte, E_lm = orig_model.compose_tables()
            E_wte_l = E_wte.detach().requires_grad_(True)
            E_lm_l = E_lm.detach().requires_grad_(True)
        else:
            E_wte = E_lm = E_wte_l = E_lm_l = None
        half = x.size(0) // 2
        with autocast_ctx:
            loss = model(x[:half], y[:half], num_iterations=active_num_iterations, mtp_weights=mtp_w,
                         wte_weight=E_wte_l, lm_head_weight=E_lm_l).mean()
        (loss * 0.5).backward()
        mg_kept, mg_alpha = mg_temporary_step(step)
        with autocast_ctx:
            loss_q = model(x[half:], y[half:], num_iterations=active_num_iterations, mtp_weights=mtp_w,
                           wte_weight=E_wte_l, lm_head_weight=E_lm_l).mean()
        (loss_q * 0.5).backward()
        with torch.no_grad():
            torch._foreach_add_(mg_owned_params, mg_kept, alpha=-mg_alpha)   # restore the owned matrices
        del mg_kept
        if has_comp:
            orig_model.backward_composed(E_wte, E_wte_l, E_lm, E_lm_l)
            del E_wte, E_lm, E_wte_l, E_lm_l
        train_loss = 0.5 * (loss.detach() + loss_q.detach())
        x, y, epoch = next(train_loader)
    else:
        if has_comp:
            with autocast_ctx:
                E_wte, E_lm = orig_model.compose_tables()
            E_wte_l = E_wte.detach().requires_grad_(True)
            E_lm_l = E_lm.detach().requires_grad_(True)
        else:
            E_wte = E_lm = E_wte_l = E_lm_l = None
        for micro_step in range(grad_accum_steps):
            with autocast_ctx:
                # MTP path returns per-token weighted loss (B*T,); mean() reduces it as
                # before. During the MTP phase this loss is the weighted multi-offset sum,
                # so the logged value runs higher than the naive run until the extra
                # offsets anneal to zero.
                loss = model(x, y, num_iterations=active_num_iterations, mtp_weights=mtp_w,
                             wte_weight=E_wte_l, lm_head_weight=E_lm_l).mean()
            train_loss = loss.detach()
            (loss / grad_accum_steps).backward()
            x, y, epoch = next(train_loader)
        if has_comp:
            orig_model.backward_composed(E_wte, E_wte_l, E_lm, E_lm_l)
            del E_wte, E_lm, E_wte_l, E_lm_l

    # Update optimizer
    lrm = get_lr_multiplier(step)
    # SWA: cosine-cycle LR in final epochs for diverse checkpoints to average
    if _swa_start_step >= 0 and step >= _swa_start_step:
        cycle_pos = (step - _swa_start_step) % steps_per_epoch
        swa_base = max(lrm, 0.05)
        lrm = 0.05 + (swa_base - 0.05) * (1 + math.cos(math.pi * cycle_pos / steps_per_epoch)) / 2
    # WD schedule:
    #   [0, wd_phase1_end_step]:              hold at weight_decay
    #   [wd_phase1_end_step, wd_phase2_end_step]: decay to wd_mid
    #   [wd_phase2_end_step, num_train_steps]:    ramp up to wd_end
    wd = np.interp(step,
        [0, wd_phase1_end_step, wd_phase2_end_step, num_train_steps],
        [args.weight_decay, args.weight_decay, args.wd_mid, args.wd_end])
    # Convert to a scale factor;
    # groups with weight_decay=0.0 (scalar params) correctly stay at zero.
    wd_scale = wd / args.weight_decay if args.weight_decay > 0 else 0.0
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if "initial_wd" not in group:
            group["initial_wd"] = group.get("weight_decay", 0.0)
        group["weight_decay"] = group["initial_wd"] * wd_scale
        if group['kind'] == 'muon':
            group["momentum"] = get_muon_momentum(step)
    optimizer.step()
    orig_model.project_composer_constraints()
    model.zero_grad(set_to_none=True)
    if ema_params is not None and step % args.update_ema_every == 0:
        torch._foreach_lerp_(ema_params, list(model.parameters()), 1 - param_ema_beta)
    train_loss_f = train_loss.item()
    synchronize()
    dt = time.time() - t0

    step += 1

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased = smooth_train_loss / (1 - ema_beta**step)
    pct = 100 * step / target_iterations
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    active_flops_per_token = schedule_flops_per_token[active_num_iterations]
    mfu = 100 * active_flops_per_token * TOTAL_BATCH_SIZE / dt / (gpu_peak_flops * ddp_world_size)
    if step > 3:
        total_training_time += dt
    steps_done = step - 3
    eta_str = f" | eta: {(target_iterations - step) * total_training_time / steps_done / 60:.1f}m" if steps_done > 0 else ""
    train_backprop_iterations = min(TRAIN_BACKPROP_ITERATIONS, active_num_iterations)
    print0(f"step {step:05d} ({pct:.2f}%) | loss: {debiased:.6f} | dt: {dt*1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f}% | iters: {active_num_iterations}{eta_str}")
    wandb_run.log({
        "step": step,
        "train/loss": debiased,
        "train/lr_multiplier": lrm,
        "train/mfu": mfu,
        "train/num_iterations": active_num_iterations,
        "train/backprop_iterations": train_backprop_iterations,
    })

    # Synchronize epoch across ranks (different ranks may exhaust data at different steps)
    if ddp:
        epoch_tensor = torch.tensor([epoch], dtype=torch.long, device=device)
        dist.all_reduce(epoch_tensor, op=dist.ReduceOp.MAX)
        epoch = epoch_tensor.item()

    # Epoch boundary: evaluate when the dataloader advances to a new epoch
    if epoch != current_epoch:
        model.eval()
        val_loader = build_val_loader()
        eval_num_iterations = get_eval_iterations(active_num_iterations)
        with autocast_ctx:
            val_bpb, val_loss = evaluate_bpb(
                model, val_loader, eval_steps, token_bytes, num_iterations=eval_num_iterations
            )
        print0(
            f"Step {step:05d} | Epoch {current_epoch} | Val BPB: {val_bpb:.6f} "
            f"| Val Loss: {val_loss:.6f} | eval iters: {eval_num_iterations} "
            f"| train iters: {active_num_iterations}"
        )
        wandb_run.log({
            "step": step,
            "epoch": current_epoch,
            "val/bpb": val_bpb,
            "val/loss": val_loss,
            "val/num_iterations": eval_num_iterations,
            "val/train_num_iterations": active_num_iterations,
            "val/train_expected_num_iterations": active_expected_num_iterations,
            "val/train_expected_effective_layers": DEPTH * active_expected_num_iterations,
            "val/train_actual_effective_layers": DEPTH * active_num_iterations,
        })
        # Save checkpoint for weight averaging
        ckpt_path = os.path.join(checkpoints_dir, f"epoch_{current_epoch:03d}.pt")
        _ckpt_state = gather_full_state_dict(orig_model, master_process)
        if master_process:
            torch.save(_ckpt_state, ckpt_path)
        del _ckpt_state
        late_ckpt_paths.append(ckpt_path)
        if len(late_ckpt_paths) > args.swa_last_epochs:
            old = late_ckpt_paths.pop(0)
            if master_process and os.path.exists(old): os.remove(old)
        # Early stopping / best-val tracking only compare max-iteration evals.
        if eval_num_iterations == NUM_ITERATIONS:
            if val_bpb < min_val_bpb:
                min_val_bpb = val_bpb
                min_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if args.patience >= 0 and epochs_without_improvement >= args.patience:
                    print0(f"Early stopping: no improvement for {args.patience} epoch(s)")
                    break

        model.train()
        current_epoch = epoch

    if args.max_train_steps > 0 and step >= args.max_train_steps:
        print0(f"Reached max_train_steps={args.max_train_steps}")
        break

    # GC management
    if step == 1:
        gc.collect(); gc.freeze(); gc.disable()

# Final EMA evaluation
if ema_params is not None:
    ema_updates = step // args.update_ema_every
    if ema_updates > 0:
        correction = 1.0 / (1.0 - param_ema_beta ** ema_updates)
        model.eval()
        with torch.no_grad():
            for p, ema in zip(model.parameters(), ema_params):
                p.copy_(ema * correction)
        val_loader = build_val_loader()
        with autocast_ctx:
            ema_bpb, ema_loss = evaluate_bpb(
                model, val_loader, eval_steps, token_bytes, num_iterations=NUM_ITERATIONS
            )
        print0(f"EMA Val BPB: {ema_bpb:.6f} | EMA Val Loss: {ema_loss:.6f} | iters: {NUM_ITERATIONS}")
        wandb_run.log({
            "step": step,
            "val/ema_bpb": ema_bpb,
            "val/ema_loss": ema_loss,
            "val/num_iterations": NUM_ITERATIONS,
        })
        val_bpb = ema_bpb
        val_loss = ema_loss
        if ema_bpb < min_val_bpb:
            min_val_bpb = ema_bpb
            min_val_loss = ema_loss

# Checkpoint weight averaging: average ALL saved late-epoch checkpoints, recency-weighted.
# (Window sweep 2026-06-05 on the wd-end-1.0 config swept exclude-last {0,1,2} × window
#  {2,3,4} × {recency,uniform}: averaging all swa_last_epochs ckpts recency-weighted beat
#  excluding the final epoch by 0.0019 same-checkpoint — recency weighting already dilutes
#  the final epoch's over-shrink, so no exclusion is needed. Bigger window > smaller.)
if len(late_ckpt_paths) >= 2:
    if ddp: dist.barrier()
    n = len(late_ckpt_paths)
    raw_w = list(range(1, n + 1))
    weights = [w / sum(raw_w) for w in raw_w]
    merged = None
    if master_process:
        ckpts = [torch.load(p, map_location="cpu", weights_only=True) for p in late_ckpt_paths]
        merged = {name: sum(weights[i] * ckpts[i][name].float() for i in range(n)) for name in ckpts[0]}
    load_and_broadcast_state_dict(orig_model, merged, master_process, ddp, device)
    model.eval()
    with autocast_ctx:
        avg_bpb, avg_loss = evaluate_bpb(model, build_val_loader(), eval_steps, token_bytes, num_iterations=NUM_ITERATIONS)
    print0(f"Ckpt avg Val BPB: {avg_bpb:.6f} | Val Loss: {avg_loss:.6f} | iters: {NUM_ITERATIONS}")
    wandb_run.log({"ckpt_avg/bpb": avg_bpb, "ckpt_avg/loss": avg_loss, "ckpt_avg/num_iterations": NUM_ITERATIONS})
    if avg_loss < min_val_loss:
        min_val_loss, min_val_bpb = avg_loss, avg_bpb

# Summary
wall_clock_time = time.time() - wall_clock_start
print0(f"Wall clock time: {wall_clock_time/60:.2f}m")
print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.2f} MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
final_train_loss = smooth_train_loss / (1 - 0.9**step) if step > 0 else float('inf')
print0(f"Final train loss: {final_train_loss:.6f}")
print0(f"Min val BPB: {min_val_bpb:.6f}")
print0(f"Min val Loss: {min_val_loss:.6f}")
wandb_run.summary["final_train_loss"] = final_train_loss
wandb_run.summary["best_val_loss"] = min_val_loss

if master_process:
    result = {
        "matrix_lr": args.matrix_lr,
        "weight_decay": args.weight_decay,
        "wd_mid": args.wd_mid,
        "wd_end": args.wd_end,
        "dropout": args.dropout,
        "num_epochs": args.num_epochs,
        "max_train_steps": args.max_train_steps,
        "xsa_mode": args.xsa_mode,
        "mtp_predict": args.mtp_predict,
        "mtp_anneal_frac": args.mtp_anneal_frac,
        "comp_bpe": not args.no_comp_bpe,
        "effective_train_tokens": step * TOTAL_BATCH_SIZE,
        "steps": step,
        "max_num_iterations": NUM_ITERATIONS,
        "train_backprop_iterations": TRAIN_BACKPROP_ITERATIONS,
        "iteration_schedule": args.iteration_schedule,
        "iteration_transition_ratio": ITERATION_TRANSITION_RATIO,
        "avg_effective_layers": DEPTH * ITERATION_SCHEDULE.avg_iterations,
        "val_loss": val_loss,
        "best_val_loss": min_val_loss,
        "wandb_url": getattr(wandb_run, "url", None),
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print0(f"Result saved to {result_path}")

# Save final model
_final_state = gather_full_state_dict(orig_model, master_process)
if master_process:
    print0(f"Saving model to {artifact_model_path}")
    torch.save(_final_state, artifact_model_path)
del _final_state

print0(f"Min val BPB: {min_val_bpb:.6f} | Min val Loss: {min_val_loss:.6f}")
total_wall_time = time.time() - _script_start
print0(f"Total wall time: {total_wall_time:.2f}s ({total_wall_time/60:.2f}m)")

wandb_run.finish()
if dist.is_initialized():
    dist.destroy_process_group()
if artifacts_log_f is not None:
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout = stdout_orig
    sys.stderr = stderr_orig
    artifacts_log_f.close()