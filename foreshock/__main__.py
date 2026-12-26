"""python -m foreshock [download | benchmark | export]"""
import argparse
import json
from pathlib import Path

from .data import download


def main() -> None:
    p = argparse.ArgumentParser(prog="foreshock", description=__doc__)
    p.add_argument("command", choices=["download", "benchmark", "export"])
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    if a.command == "download":
        download(a.data)
    elif a.command == "benchmark":
        from .evaluate import benchmark

        out = Path("results/benchmark.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(benchmark(a.data), indent=1))
        print(f"wrote {out}")
    else:
        from .export import export

        export(a.data, Path("web/data"), json.loads(Path("results/benchmark.json").read_text()))


if __name__ == "__main__":
    main()
