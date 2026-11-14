#!/usr/bin/env bash
# Downloads datasets into data/ (git-ignored). Safe to re-run: skips files already present.
#   MNIST           -> data/mnist/*-ubyte     (step 6)
#   TinyShakespeare -> data/tinyshakespeare.txt (steps 9-14)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/mnist

fetch() { # url dest
    [ -s "$2" ] && return
    echo "fetching $2"
    curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

mnist=https://ossci-datasets.s3.amazonaws.com/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    if [ ! -s "data/mnist/$f" ]; then
        fetch "$mnist/$f.gz" "data/mnist/$f.gz"
        gunzip -f "data/mnist/$f.gz"
    fi
done

fetch https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt data/tinyshakespeare.txt
