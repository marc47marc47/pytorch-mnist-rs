#!/bin/sh

pwd
if [ ! -f "./data/t10k-images-idx3-ubyte" ]; then
	sh download-mnist.sh
fi
cargo run --release -- --epochs 5 --interactive-test
