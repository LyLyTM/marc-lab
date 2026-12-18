"""Benchmark tables for marc-lab. Run: python benchmarks/bench_marc.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marc_lab.core import (  # noqa: E402
    final_loss,
    memory_saving,
    projection_error,
    run_quadratic,
    spectrum_capture,
    state_scalars,
    static_errors,
)


def table(title):
    print(f"\n== {title} ==")


def main():
    table("1. Static: relative v error, direct vs Marc (entry_share=0.5)")
    print("rho    direct_v  marc_v  gain    direct_u  marc_u")
    for rho in (0.2, 0.5, 0.8, 0.95):
        e = static_errors(rho=rho, entry_share=0.5)
        print(f"{rho:.2f}   {e['direct_v']:.3f}     {e['marc_v']:.3f}   "
              f"{100 * (1 - e['marc_v'] / e['direct_v']):5.1f}%  "
              f"{e['direct_u']:.3f}     {e['marc_u']:.3f}")

    table("2. Static: entry-level share of innovation energy (rho=0.8)")
    print("entry  direct_v  marc_v  gain")
    for es in (0.0, 0.25, 0.5, 0.9):
        e = static_errors(rho=0.8, entry_share=es)
        print(f"{es:.2f}   {e['direct_v']:.3f}     {e['marc_v']:.3f}   "
              f"{100 * (1 - e['marc_v'] / e['direct_v']):5.1f}%")

    table("3. Static: finite-sample EMA noise (rho=0.8, entry=0.25)")
    print("window T   direct_v  marc_v  gain")
    for t in (None, 1000, 100, 10):
        e = static_errors(rho=0.8, entry_share=0.25, sample_window=t)
        label = "inf" if t is None else str(t)
        print(f"{label:>8}   {e['direct_v']:.3f}     {e['marc_v']:.3f}   "
              f"{100 * (1 - e['marc_v'] / e['direct_v']):5.1f}%")

    table("4. Spectrum: row+column capture of log-scale variance (16x16)")
    print("decay  aligned  random  k/d    first omitted eig  tail")
    for decay in (0.0, 0.5, 1.0, 2.0):
        c = spectrum_capture(decay=decay)
        print(f"{decay:.1f}    {c['aligned_capture']:.3f}    "
              f"{c['random_capture']:.3f}   {c['random_expected']:.3f}  "
              f"{c['first_omitted_eigenvalue']:.5f}            "
              f"{c['tail_mass']:.3f}")

    table("5. Projection error vs amplitude (aligned, decay=1)")
    for amp in (0.5, 1.0, 2.0):
        print(f"amp={amp:.1f}  E||x-Px||^2={projection_error(amp, seed=2 + int(amp * 2)):.4f}  "
              f"per amp^2={projection_error(amp, seed=2 + int(amp * 2)) / amp ** 2:.4f}")

    table("6. Quadratic dynamics: loss trace (mean of 8 seeds)")
    print("kind    " + "  ".join(f"t={t}" for t in range(100, 700, 100)))
    for kind in ("adam", "marc", "direct", "sgd"):
        traces = [run_quadratic(kind, seed=s) for s in range(8)]
        mean = [sum(col) / len(col) for col in zip(*traces)]
        print(f"{kind:<7} " + "  ".join(f"{v:.5f}" for v in mean))

    table("7. Quadratic: final loss vs learning rate")
    print("lr     adam     marc     direct   marc/adam  direct/adam")
    for lr in (0.01, 0.03, 0.05, 0.1, 0.3):
        a, m_, d = (final_loss(k, lr=lr) for k in ("adam", "marc", "direct"))
        print(f"{lr:.2f}   {a:.5f}  {m_:.5f}  {d:.5f}  {m_ / a:.2f}       {d / a:.2f}")

    table("8. Quadratic: final loss vs beta2 (innovation gain)")
    print("beta2   adam     marc     direct")
    for b2 in (0.9, 0.99, 0.999):
        a, m_, d = (final_loss(k, beta2=b2) for k in ("adam", "marc", "direct"))
        print(f"{b2:.3f}   {a:.5f}  {m_:.5f}  {d:.5f}")

    table("9. Drift: noise scales permuted at step 300")
    print("kind    no drift  drift    ratio")
    for kind in ("adam", "marc", "direct", "sgd"):
        base, dr = final_loss(kind), final_loss(kind, drift=True)
        print(f"{kind:<7} {base:.5f}   {dr:.5f}  {dr / base:.2f}")

    table("10. State and peak-memory accounting (1024x1024 matrix)")
    for kind in ("adam", "marc", "direct", "sgd"):
        print(f"{kind:<7} {state_scalars(kind, 1024, 1024):>10,} scalars")
    for frac in (0.2, 0.44, 0.6):
        out = memory_saving(1024, 1024, state_fraction=frac)
        print(f"state_fraction={frac:.2f}  peak saving="
              f"{100 * out['peak_saving']:.1f}%")


if __name__ == "__main__":
    main()
