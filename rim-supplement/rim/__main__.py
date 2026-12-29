"""Allow python -m rim in the standalone package."""
import os

# These are small matrix operations. Respect explicit operator settings.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
