#!/bin/sh
exec cargo run --quiet --release --locked -- fit --config cfg/config.yaml "$@"
