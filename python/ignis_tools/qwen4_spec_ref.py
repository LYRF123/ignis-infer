"""Independent, token-at-a-time FP64 implementation of the M2 text equations."""

import math

import torch
from torch.nn import functional as F


def norm(x, weight, eps, width, one_plus=True):
    groups = x.reshape(-1, width)
    normalized = groups * torch.rsqrt(groups.square().mean(dim=-1, keepdim=True) + eps)
    normalized = normalized.reshape(x.shape)
    return normalized * (1 + weight if one_plus else weight)


def hyper(module, streams, width, eps):
    n = streams.numel() // width
    x = norm(streams, module.hc_norm.weight, eps, width)
    low = F.silu(F.linear(x, module.input_mix_weight_down.weight) / n)
    mix = torch.sigmoid(F.linear(low, module.input_mix_weight_up.weight))
    mixed = (mix * x).reshape(n, width).mean(dim=0)
    inj = None
    if module.block_inject_weight is not None:
        inj = 2 * torch.sigmoid(F.linear(x, module.block_inject_weight.weight) / n)
    return mixed, inj


def convolve(value, history, weight, dilation):
    depth = (weight.shape[-1] - 1) * dilation
    pos = len(history)
    history.append(value)
    result = torch.zeros_like(value)
    for k in range(weight.shape[-1]):
        source = pos - depth + k * dilation
        if source >= 0:
            result = result + history[source] * weight[:, 0, k]
    return F.silu(result)


def ple(layer, streams, history, conv, cfg):
    embedding = layer.ple_embedding
    t0 = history[-1]
    eos = embedding.eos_token_id
    t1 = history[-2] if len(history) >= 2 else eos
    t2 = history[-3] if len(history) >= 3 and t1 != eos else eos
    m0, m1, m2 = embedding.layer_multipliers.tolist()
    mix2 = (t0 * m0) ^ (t1 * m1)
    mix3 = mix2 ^ (t2 * m2)
    rows = [(mix2 if h < embedding.heads_per_ngram else mix3) % size + off
            for h, (size, off) in enumerate(zip(embedding.head_vocab_sizes, embedding.head_offsets))]
    emb = embedding.ngram_embedding(torch.tensor(rows, device=streams.device)).flatten()
    h, n, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    key = norm(F.linear(emb, layer.key_proj.weight), layer.norm_key.weight, eps, h).reshape(n, h)
    query = norm(streams, layer.norm_query.weight, eps, h).reshape(n, h)
    val = F.linear(emb, layer.value_proj.weight)
    score = (key * query).sum(dim=-1) / math.sqrt(h)
    gv = (torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt())[:, None] * val).flatten()
    cv = norm(gv, layer.norm_conv.weight, eps, h)
    return gv + convolve(cv, conv, layer.conv1d.weight, cfg.ngram_size)


def delta(layer, x, history, state, cfg):
    hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    raw = F.linear(x, layer.in_proj_qkv.weight)
    q, k, v = convolve(raw, history, layer.conv1d.weight, 1).split((hk * dk, hk * dk, hv * dv))
    q, k, v = q.reshape(hk, dk), k.reshape(hk, dk), v.reshape(hv, dv)
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(dk)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(F.linear(x, layer.in_proj_b.weight))
    g = -torch.exp(layer.A_log) * F.softplus(F.linear(x, layer.in_proj_a.weight) + layer.dt_bias)
    z = F.linear(x, layer.in_proj_z.weight).reshape(hv, dv)
    result = []
    for h in range(hv):
        key, query = k[h // (hv // hk)], q[h // (hv // hk)]
        s = state[h] * torch.exp(g[h])
        correction = beta[h] * (v[h] - key @ s)
        state[h] = s + key[:, None] * correction[None, :]
        o = query @ state[h]
        gate = torch.sigmoid(z[h]) if cfg.output_gate_type == "sigmoid" else F.silu(z[h])
        result.append(norm(o, layer.norm.weight, cfg.rms_norm_eps, dv, False) * gate)
    return F.linear(torch.cat(result), layer.out_proj.weight)


def rotate(x, rope, pos):
    c, s = rope[0][pos], rope[1][pos]
    half = c.numel()
    a, b = x[..., :half], x[..., half:2 * half]
    return torch.cat((a * c - b * s, b * c + a * s, x[..., 2 * half:]), dim=-1)


def qsa(layer, x, keys, values, partial, groups, rope, pos, cfg):
    h, kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q, gate = F.linear(x, layer.q_proj.weight).reshape(h, 2 * d).split(d, dim=-1)
    q = rotate(norm(q, layer.q_norm.weight, cfg.rms_norm_eps, d), rope, pos)
    k = F.linear(x, layer.k_proj.weight).reshape(kv, d)
    keys.append(rotate(norm(k, layer.k_norm.weight, cfg.rms_norm_eps, d), rope, pos))
    values.append(F.linear(x, layer.v_proj.weight).reshape(kv, d))

    index = layer.indexer
    n, di, group = cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio
    iq, ik = F.linear(x, index.index_qk_proj.weight).split((n * di, di))
    iq = rotate(norm(iq.reshape(n, di), index.q_layernorm.weight, cfg.rms_norm_eps, di), rope, pos)
    partial.append(ik)
    if len(partial) == group:
        avg = torch.stack(partial).mean(dim=0)
        groups.append(rotate(norm(avg, index.k_layernorm.weight, cfg.rms_norm_eps, di), rope, pos + 1 - group))
        partial.clear()

    if len(groups) * group > cfg.indexer_budget:
        scores = ((iq @ torch.stack(groups).T).relu().sum(dim=0) / math.sqrt(di)).tolist()
        top = sorted(range(len(groups)), key=lambda j: (-scores[j], j))[:cfg.indexer_budget // group]
        selected = [p for j in sorted(top) for p in range(group * j, group * (j + 1))]
        selected += list(range(group * len(groups), pos + 1))
    else:
        selected = list(range(pos + 1))
    gathered_k = torch.stack([keys[p] for p in selected])
    gathered_v = torch.stack([values[p] for p in selected])
    result = []
    for head in range(h):
        g = head // (h // kv)
        attn = torch.softmax((gathered_k[:, g] @ q[head]) / math.sqrt(d), dim=0)
        result.append((attn @ gathered_v[:, g]) * torch.sigmoid(gate[head]))
    return F.linear(torch.cat(result), layer.o_proj.weight)


def moe(layer, x, cfg):
    logits = F.linear(x, layer.gate.weight)
    selected = sorted(range(cfg.num_experts), key=lambda e: (-logits[e].item(), e))[:cfg.num_experts_per_tok]
    probs = logits.softmax(dim=0)[selected]
    if cfg.norm_topk_prob:
        probs = probs / probs.sum()
    result = torch.zeros_like(x)
    for e, prob in sorted(zip(selected, probs), key=lambda route: route[0]):
        gate, up, down = (layer.experts.weight(w) for w in layer.experts.experts[e])
        act = F.silu(F.linear(x, gate)) * F.linear(x, up)
        result = result + prob * F.linear(act, down)
    shared = layer.shared_expert
    hidden = F.silu(F.linear(x, shared.gate_proj.weight)) * F.linear(x, shared.up_proj.weight)
    return result + torch.sigmoid(F.linear(x, layer.shared_expert_gate.weight)) * F.linear(hidden, shared.down_proj.weight)


@torch.inference_mode()
def forward(model, ids):
    cfg = model.config
    h, n, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    device = model.lm_head.weight.device
    r = int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"])
    f = 1.0 / (cfg.rope_parameters["rope_theta"] ** (torch.arange(0, r, 2, device=device, dtype=torch.float32) / r))
    angles = torch.arange(len(ids), device=device, dtype=torch.float32)[:, None] * f
    rope = angles.cos().double(), angles.sin().double()
    token_ids = []
    delta_hist, ssm, ple_hist, k_cache, v_cache, tails, pools = ({} for _ in range(7))
    logits = []
    for pos, token in enumerate(ids):
        token_ids.append(token)
        streams = model.model.embed_tokens.weight[token].repeat(n)
        for i, layer in enumerate(model.model.layers):
            if layer.ple is not None:
                streams = streams + ple(layer.ple, streams, token_ids, ple_hist.setdefault(i, []), cfg)
            x, inj = hyper(layer.attn_hyper_connection, streams, h, eps)
            if layer.layer_type == "linear_attention":
                if i not in ssm:
                    ssm[i] = torch.zeros((cfg.linear_num_value_heads, cfg.linear_key_head_dim,
                                          cfg.linear_value_head_dim), dtype=torch.float64, device=device)
                out = delta(layer.linear_attn, x, delta_hist.setdefault(i, []), ssm[i], cfg)
            else:
                out = qsa(layer.self_attn, x, k_cache.setdefault(i, []), v_cache.setdefault(i, []),
                          tails.setdefault(i, []), pools.setdefault(i, []), rope, pos, cfg)
            streams = streams + (inj[:, None] * out).flatten()
            x, inj = hyper(layer.mlp_hyper_connection, streams, h, eps)
            streams = streams + (inj[:, None] * moe(layer.mlp, x, cfg)).flatten()
        hidden, _ = hyper(model.model.hyper_connection_mixer, streams, h, eps)
        logits.append(F.linear(hidden, model.lm_head.weight))
    return torch.stack(logits)
