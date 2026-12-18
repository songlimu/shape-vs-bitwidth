"""Feasibility of the small tiers of the B scale axis at byte level.

Same formula/constraints as the method doc (3.3):
    N = V*d + L*(2*d^2 + 2*d*h + 3*d*f + 2*d) + d,  V=256
    f solved from N; keep f/d in [mlp_lo, mlp_hi], |N-target| <= 0.5%,
    and d/L in [dl_lo, dl_hi]. d multiples of head_dim, L in [1, 80].

Goal: does 60K / 300K admit a usable shape grid (>=3-4 shapes), and does
changing head_dim or the MLP / d/L bounds rescue them?
"""


def enumerate_tier(target, head_dim, mlp_lo=3.0, mlp_hi=4.2,
                   dl_lo=8.0, dl_hi=140.0, dev_max=0.005, lmin=1):
    V, h = 256, head_dim
    out = []
    for L in range(lmin, 81):
        for d in range(head_dim, 4096 + 1, head_dim):
            if d == 0:
                continue
            rhs_per_layer = (target - V * d - d) / L
            num = rhs_per_layer - (2 * d * d + 2 * d * h + 2 * d)
            if 3 * d == 0:
                continue
            fi = round(num / (3 * d))
            if fi < 1:
                continue
            per = 2 * d * d + 2 * d * h + 3 * d * fi + 2 * d
            n = V * d + L * per + d
            if abs(n - target) / target > dev_max:
                continue
            r = fi / d
            if r < mlp_lo or r > mlp_hi:
                continue
            dl = d / L
            if dl < dl_lo or dl > dl_hi:
                continue
            out.append((dl, d, L, fi, n, r))
    # dedupe by (d, L)
    seen, res = set(), []
    for dl, d, L, fi, n, r in sorted(out):
        if (d, L) in seen:
            continue
        seen.add((d, L))
        res.append((dl, d, L, fi, n, r))
    return res


def summarize(target, label, head_dim, **kw):
    cfgs = enumerate_tier(target, head_dim, **kw)
    if not cfgs:
        print(f"  {label:>6} h={head_dim:>2}: 0 shapes")
        return
    dls = [c[0] for c in cfgs]
    names = " ".join(f"{c[0]:.0f}" for c in cfgs)
    print(f"  {label:>6} h={head_dim:>2}: {len(cfgs)} shapes, "
          f"d/L {dls[0]:.1f}..{dls[-1]:.1f} (spread {dls[-1]/dls[0]:.1f}x)  [{names}]")


if __name__ == "__main__":
    tiers = [(60_000, "60K"), (300_000, "300K"), (1_000_000, "1M"),
             (3_000_000, "3M"), (10_000_000, "10M")]
    print("=== head_dim 32, MLP [3.0,4.2], d/L [8,140] (current) ===")
    for t, lbl in tiers:
        summarize(t, lbl, 32)

    print("\n=== head_dim 16, MLP [3.0,4.2], d/L [8,140] ===")
    for t, lbl in tiers[:3]:
        summarize(t, lbl, 16)

    print("\n=== head_dim 8, MLP [3.0,4.2], d/L [8,140] ===")
    for t, lbl in tiers[:3]:
        summarize(t, lbl, 8)

    print("\n=== head_dim 32, MLP [2.5,4.5], d/L [8,140] (relaxed MLP) ===")
    for t, lbl in tiers[:3]:
        summarize(t, lbl, 32, mlp_lo=2.5, mlp_hi=4.5)

    print("\n=== head_dim 32, MLP [3.0,4.2], d/L [4,140], L>=1 (relaxed d/L + L=1) ===")
    for t, lbl in tiers[:3]:
        summarize(t, lbl, 32, dl_lo=4.0, lmin=1)
