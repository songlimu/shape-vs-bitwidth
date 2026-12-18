"""Shape table for the v7 grid: five parameter tiers, 3-5 widths each.

Vocabulary is 4096 (data_v21_4k). All shapes match their tier within 0.3% of
total parameters; the FFN width is solved from the parameter count so the MLP
ratio stays between 3.3 and 3.7.

d/L levels per tier (width / layers):
- 6M:   5.1, 17.5, 42.7
- 12M:  8.0, 19.7, 40.0, 112.0
- 24M:  9.1, 18.8, 32.0, 49.8, 115.2
- 48M:  9.1, 16.0, 24.9, 36.6, 52.4
- 100M: 11.5, 17.7, 25.0, 35.6, 46.9
"""
from config import ModelConfig, count_params

VOCAB_SIZE = 4096
HEAD_DIM = 64
TOKENS_PER_PARAM = 20  # main grid budget: 20 tokens per parameter (see docs, equal-token design)

SHAPES = [
    # tier          name         L    d   ffn  batch accum
    dict(tier=6_000_000, name="p6_d05", n_layers=25, d_model=128, ffn_dim=442, batch=16, grad_accum=1),
    dict(tier=6_000_000, name="p6_d18", n_layers=11, d_model=192, ffn_dim=651, batch=16, grad_accum=1),
    dict(tier=6_000_000, name="p6_d43", n_layers=6, d_model=256, ffn_dim=860, batch=16, grad_accum=1),

    dict(tier=12_000_000, name="p12_d08", n_layers=24, d_model=192, ffn_dim=640, batch=16, grad_accum=1),
    dict(tier=12_000_000, name="p12_d20", n_layers=13, d_model=256, ffn_dim=883, batch=16, grad_accum=1),
    dict(tier=12_000_000, name="p12_d40", n_layers=8, d_model=320, ffn_dim=1135, batch=16, grad_accum=1),
    dict(tier=12_000_000, name="p12_d112", n_layers=4, d_model=448, ffn_dim=1549, batch=16, grad_accum=1),

    dict(tier=24_000_000, name="p24_d09", n_layers=28, d_model=256, ffn_dim=853, batch=16, grad_accum=1),
    dict(tier=24_000_000, name="p24_d19", n_layers=17, d_model=320, ffn_dim=1134, batch=16, grad_accum=1),
    dict(tier=24_000_000, name="p24_d32", n_layers=12, d_model=384, ffn_dim=1323, batch=16, grad_accum=1),
    dict(tier=24_000_000, name="p24_d50", n_layers=9, d_model=448, ffn_dim=1490, batch=16, grad_accum=1),
    dict(tier=24_000_000, name="p24_d115", n_layers=5, d_model=576, ffn_dim=2077, batch=16, grad_accum=1),

    dict(tier=48_000_000, name="p48_d09", n_layers=35, d_model=320, ffn_dim=1133, batch=16, grad_accum=1),
    dict(tier=48_000_000, name="p48_d16", n_layers=24, d_model=384, ffn_dim=1380, batch=16, grad_accum=1),
    dict(tier=48_000_000, name="p48_d25", n_layers=18, d_model=448, ffn_dim=1566, batch=16, grad_accum=1),
    dict(tier=48_000_000, name="p48_d37", n_layers=14, d_model=512, ffn_dim=1750, batch=16, grad_accum=1),
    dict(tier=48_000_000, name="p48_d52", n_layers=11, d_model=576, ffn_dim=1974, batch=16, grad_accum=1),

    dict(tier=100_000_000, name="p100_d12", n_layers=39, d_model=448, ffn_dim=1531, batch=8, grad_accum=2),
    dict(tier=100_000_000, name="p100_d18", n_layers=29, d_model=512, ffn_dim=1813, batch=8, grad_accum=2),
    dict(tier=100_000_000, name="p100_d25", n_layers=23, d_model=576, ffn_dim=2029, batch=8, grad_accum=2),
    dict(tier=100_000_000, name="p100_d36", n_layers=18, d_model=640, ffn_dim=2348, batch=8, grad_accum=2),
    dict(tier=100_000_000, name="p100_d47", n_layers=15, d_model=704, ffn_dim=2553, batch=8, grad_accum=2),
]


def to_model_config(shape):
    d = shape["d_model"]
    return ModelConfig(
        vocab_size=VOCAB_SIZE,
        d_model=d,
        n_layers=shape["n_layers"],
        n_heads=d // HEAD_DIM,
        n_kv_heads=1,
        head_dim=HEAD_DIM,
        ffn_dim=shape["ffn_dim"],
        max_seq_len=512,
        rope_theta=10000.0,
        tie_embeddings=True,
        # 1/sqrt(2L) branch scaling was measured on the 16k grid: p30_deep went
        # from 4.0122 to 3.9965 full-val loss, a 4-sigma gain that moved deep
        # from last to second. Default on for the v7 grid.
        residual_scaled=True,
    )


def shape_params(shape):
    return count_params(to_model_config(shape))


def shape_tokens(shape, mult=1.0):
    return int(shape["tier"] * TOKENS_PER_PARAM * mult)


def describe():
    lines = []
    for s in SHAPES:
        n = shape_params(s)
        delta = (n - s["tier"]) / s["tier"] * 100
        emb = VOCAB_SIZE * s["d_model"]
        lines.append(
            f"{s['name']:<10} tier={s['tier']/1e6:>3.0f}M  L={s['n_layers']:>2} d={s['d_model']:>3} "
            f"ffn={s['ffn_dim']:>4} r={s['ffn_dim']/s['d_model']:.2f} d/L={s['d_model']/s['n_layers']:>5.1f} "
            f"params={n/1e6:>6.3f}M ({delta:+.2f}%) emb={emb/n*100:4.1f}%"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
