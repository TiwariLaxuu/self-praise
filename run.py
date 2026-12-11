"""Command line entry point.

  python run.py --smoke                                  # tiny end-to-end check
  python run.py --conds random,self --rounds 3           # real run
  python run.py --plot --out results                     # figure + monitor report
"""
import argparse
from dataclasses import fields, replace

from selfpraise.config import Config, CONDITIONS, SMOKE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    for f in fields(Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    cfg = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
    if a.plot:
        from selfpraise.plotting import plot
        plot(cfg.out, cfg.delta)
        return
    if a.smoke:
        cfg = replace(cfg, **SMOKE)
    from selfpraise.model import get_device
    from selfpraise.data import load_data
    from selfpraise.loop import run_condition
    device = get_device()
    print("device:", device, "| out:", cfg.out)
    train, test = load_data(cfg.n_train, cfg.n_test, cfg.seed)
    for c in a.conds.split(","):
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c!r}; choose from {CONDITIONS}")
        run_condition(c, cfg, device, train, test)
    print(f"\nDone. Next: python run.py --plot --out {cfg.out}")


if __name__ == "__main__":
    main()
