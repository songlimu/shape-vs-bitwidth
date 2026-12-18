"""Model configuration and parameter-count search."""
from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_dim: int
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    residual_scaled: bool = False

    def to_dict(self):
        return asdict(self)


def count_params(cfg: ModelConfig) -> int:
    d, V, f, L = cfg.d_model, cfg.vocab_size, cfg.ffn_dim, cfg.n_layers
    emb = V * d
    per_layer = (
        d * d
        + 2 * d * (cfg.n_kv_heads * cfg.head_dim)
        + d * d
        + 3 * d * f
        + 2 * d
    )
    total = emb + L * per_layer + d
    if not cfg.tie_embeddings:
        total += V * d
    return total


def _round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def make_config(
    target_params: int,
    aspect_ratio: float,
    mlp_ratio: float,
    vocab_size: int,
    head_dim: int = 64,
    max_seq_len: int = 512,
    residual_scaled: bool = False,
) -> tuple[ModelConfig, int]:
    """Search (n_layers, d_model) closest to target params and aspect ratio."""
    best = None
    for n_layers in range(4, 49):
        d_center = int(round(aspect_ratio * n_layers))
        for d in range(max(128, d_center - 128), d_center + 129, head_dim):
            n_heads = max(1, d // head_dim)
            d = n_heads * head_dim
            n_kv_heads = max(1, n_heads // 4)
            while n_heads % n_kv_heads != 0:
                n_kv_heads -= 1
            ffn = _round_up(int(round(mlp_ratio * d)), 256)
            cfg = ModelConfig(
                vocab_size=vocab_size,
                d_model=d,
                n_layers=n_layers,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                ffn_dim=ffn,
                max_seq_len=max_seq_len,
                residual_scaled=residual_scaled,
            )
            n = count_params(cfg)
            # Prefer parameter match, then aspect-ratio match.
            score = abs(n - target_params) / target_params
            score += 0.05 * abs((d / n_layers) - aspect_ratio) / max(aspect_ratio, 1e-6)
            if best is None or score < best[0]:
                best = (score, n, cfg)
    return best[2], best[1]


if __name__ == "__main__":
    for ar in (16, 32, 64):
        cfg, n = make_config(50_000_000, ar, 3.5, 16384)
        print(
            f"aspect={ar:>3}  L={cfg.n_layers:>2} d={cfg.d_model:>4} "
            f"heads={cfg.n_heads:>2} kv={cfg.n_kv_heads} ffn={cfg.ffn_dim:>5} "
            f"params={n/1e6:.2f}M  d/L={cfg.d_model/cfg.n_layers:.1f}"
        )
