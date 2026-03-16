import sys

from absl import app

from train import main as train_main


if __name__ == "__main__":
    if "--help" in sys.argv:
        app.run(train_main)
    else:
        train_main(sys.argv)
