"""Check the worker GPU and the prepared run before launching the arrays."""

from protocol import config, require_gpu, run_identity


if __name__ == "__main__":
    run_identity()
    require_gpu(config())
