"""Shape table for the byte-level TinyStories grid (vocabulary 256).

One token is one byte. Head dimension 32 makes widths multiples of 32, which is
what allows a dense grid of depth-to-width ratios at these parameter counts.
All shapes are within 0.5% of their tier target; MLP ratios lie in 3.0-4.2.

- 1M:  d/L 10.7 / 25.6 / 32.0 / 53.3 / 96.0
- 3M:  d/L 8.5  / 17.8 / 32.0 / 44.8 / 96.0
- 10M: d/L 9.1  / 14.9 / 21.3 / 32.0 / 58.7
"""
from config import ModelConfig, count_params

VOCAB_SIZE = 256
HEAD_DIM = 32
TOKENS_PER_PARAM = 20  # main default; per-budget values come from en_run.py

SHAPES = [
    # 1M
    dict(tier=1_000_000, name="e1_d11", n_layers=9, d_model=96, ffn_dim=290),
    dict(tier=1_000_000, name="e1_d26", n_layers=5, d_model=128, ffn_dim=396),
    dict(tier=1_000_000, name="e1_d32", n_layers=4, d_model=128, ffn_dim=522),
    dict(tier=1_000_000, name="e1_d53", n_layers=3, d_model=160, ffn_dim=537),
    dict(tier=1_000_000, name="e1_d96", n_layers=2, d_model=192, ffn_dim=675),
    # 3M
    dict(tier=3_000_000, name="e3_d09", n_layers=15, d_model=128, ffn_dim=408),
    dict(tier=3_000_000, name="e3_d18", n_layers=9, d_model=160, ffn_dim=556),
    dict(tier=3_000_000, name="e3_d32", n_layers=6, d_model=192, ffn_dim=704),
    dict(tier=3_000_000, name="e3_d45", n_layers=5, d_model=224, ffn_dim=704),
    dict(tier=3_000_000, name="e3_d96", n_layers=3, d_model=288, ffn_dim=915),
    # 10M
    dict(tier=10_000_000, name="e10_d09", n_layers=21, d_model=192, ffn_dim=673),
    dict(tier=10_000_000, name="e10_d15", n_layers=15, d_model=224, ffn_dim=815),
    dict(tier=10_000_000, name="e10_d21", n_layers=12, d_model=256, ffn_dim=885),
    dict(tier=10_000_000, name="e10_d32", n_layers=9, d_model=288, ffn_dim=1062),
    dict(tier=10_000_000, name="e10_d59", n_layers=6, d_model=352, ffn_dim=1307),
]

BATCH = 16
SEQ = 512
GRAD_ACCUM = 1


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
        max_seq_len=SEQ,
        rope_theta=10000.0,
        tie_embeddings=True,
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
        d = s["d_model"]
        lines.append(
            f"{s['name']:<10} tier={s['tier']/1e6:>4.0f}M L={s['n_layers']:>2} d={d:>3} "
            f"ffn={s['ffn_dim']:>4} r={s['ffn_dim']/d:.2f} d/L={d/s['n_layers']:>5.1f} "
            f"params={n/1e6:>6.3f}M ({(n-s['tier'])/s['tier']*100:+.2f}%)"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
