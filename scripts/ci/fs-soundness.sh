#!/usr/bin/env bash
set -euo pipefail

cargo nextest run \
  -p jolt-verifier \
  --test fs_obligations \
  --features fs-audit \
  --cargo-quiet

cargo nextest run \
  -p jolt-verifier \
  --test fs_attacks \
  --features fs-audit,prover-fixtures \
  --cargo-quiet

cargo nextest run \
  -p jolt-verifier \
  --test fs_attacks \
  --features fs-audit,prover-fixtures,zk \
  --cargo-quiet

cargo nextest run \
  -p jolt-verifier \
  --test fs_attacks \
  --features akita,fs-audit,prover-fixtures \
  --cargo-quiet

cargo nextest run \
  -p jolt-verifier \
  --test fs_attacks \
  --features akita,zk,fs-audit,prover-fixtures \
  --cargo-quiet
