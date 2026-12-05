"""Example hook for an EP8 SGLang prefill worker with prepared INT8 EP input."""
import ctypes as ct
import hashlib
from pathlib import Path


POINTERS = ('peers signals counts offsets routes experts error x act w1 w2 r1 r2 '
            'scale act_scale s1 s2 rs1 rs2 gate out group').split()
OFFSETS = 'xo so io wo co'.split()
INTEGER_FIELDS = 'rank tokens capacity max_rows epoch'.split()
TRAILING_POINTERS = ('ticks inverse sw1 sw2 swscale1 swscale2 sg sd sq ss recv_stats '
                     'shared_pack audit_shared_raw').split()


class Args(ct.Structure):
    _fields_ = ([(name, ct.c_void_p) for name in POINTERS]
                + [(name, ct.c_uint64) for name in OFFSETS]
                + [(name, ct.c_int) for name in INTEGER_FIELDS]
                + [(name, ct.c_void_p) for name in TRAILING_POINTERS])


class Limits(ct.Structure):
    _fields_ = [('blocks', ct.c_int), ('regs', ct.c_int), ('local', ct.c_int)]


def pack_shared_weight(weight, gate):
    """Convert contiguous transposed INT8 storage to the paired W8 layout once per layer."""
    import torch

    k, n = weight.shape
    if weight.dtype != torch.int8 or (k, n) != ((5120, 4608) if gate else (2304, 5120)):
        raise ValueError('unexpected shared expert weight type or shape')
    packed = weight.T.contiguous()
    if gate:
        return packed.view(2, n // 128, 2, 2, 16, k // 32, 4, 8).permute(1, 5, 0, 2, 6, 4, 3, 7).contiguous()
    return packed.view(n // 128, 4, 2, 16, k // 32, 4, 8).permute(0, 4, 1, 5, 3, 2, 6).contiguous()


class FusionLauncher:
    def __init__(self, library_path, stream):
        self.lib = ct.CDLL(str(Path(library_path).resolve(strict=True)))
        self.lib.prepare_moe.argtypes = [ct.c_int, ct.POINTER(Limits)]
        self.lib.launch_moe.argtypes = [ct.POINTER(Args), ct.c_int, ct.c_int, ct.c_void_p, ct.POINTER(ct.c_int)]
        self.lib.initialize_exact_bf16_silu.argtypes = [ct.c_void_p, ct.c_void_p]
        self.limits = Limits()
        check(self.lib.prepare_moe(3, ct.byref(self.limits)), 'prepare_moe')
        values = ct.create_string_buffer(2 * 65536)
        check(self.lib.initialize_exact_bf16_silu(stream, ct.addressof(values)), 'initialize_exact_bf16_silu')
        lut_sha = '891019f11e175dd9c1cc2c2f3c19db9cf197ea03afe6f4417259d06b109e9b8d'
        if hashlib.sha256(values.raw).hexdigest() != lut_sha:
            raise ValueError('SiLU BF16 table differs from the reference')

    def launch(self, ep_buffer, workspace, rank, epoch, tokens, stream):
        capacity = ep_buffer.num_max_tokens_per_rank
        if not (0 <= rank < 8 and 0 <= tokens <= capacity and 0 < epoch < 2**31):
            raise ValueError('invalid rank, epoch or token count')
        if not (ep_buffer.num_experts == 392 and ep_buffer.num_topk == 6):
            raise ValueError('kernel requires 392 physical experts on EP8, with Top-K 6')
        missing = (set(POINTERS + TRAILING_POINTERS) - {'ticks', 'audit_shared_raw'}) - workspace.keys()
        if missing:
            raise ValueError(f'missing workspace tensors: {sorted(missing)}')

        args = Args()
        for name in POINTERS + TRAILING_POINTERS:
            tensor = workspace.get(name)
            setattr(args, name, tensor.data_ptr() if tensor is not None else None)
        arena = ep_buffer.buffer.data_ptr()
        for name, tensor in zip(OFFSETS, (ep_buffer.x, ep_buffer.x_sf, ep_buffer.topk_idx,
                                          ep_buffer.topk_weights, ep_buffer.combine)):
            setattr(args, name, tensor.data_ptr() - arena)
        args.rank, args.epoch, args.tokens = rank, epoch, tokens
        args.capacity, args.max_rows = capacity, workspace['routes'].numel()
        used = ct.c_int()
        check(self.lib.launch_moe(ct.byref(args), 3, self.limits.blocks, stream, ct.byref(used)), 'launch_moe')
        return used.value


def check(status, function):
    if status:
        raise RuntimeError(f'{function} returned HIP error {status}')
