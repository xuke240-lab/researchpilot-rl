"""Resume MNIST: python resume.py --resume experiments/mnist_run01/last.pt ..."""

import runpy

if __name__ == "__main__":
    runpy.run_module("experiments.train_mnist", run_name="__main__")
