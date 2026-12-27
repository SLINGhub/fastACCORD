#!/bin/sh
exec cargo run --quiet --release --locked -- debias --config cfg/config_debias.yaml "$@"
