#!/usr/bin/env bash
# Build the unmodified vendor archive in a separate writable directory.
set -euo pipefail
if (($# != 2)); then
  echo "usage: build-upstream.sh MUMPS_5.9.2.tar.gz BUILD_PARENT" >&2
  exit 2
fi
: "${METIS_ROOT:?set METIS_ROOT to a METIS installation with headers}"
: "${MPI_ROOT:?set MPI_ROOT to an Open MPI installation}"
archive=$(realpath "$1")
mkdir -p "$2"
cd "$2"
if [[ -e MUMPS_5.9.2 ]]; then
  echo "Use an empty build location for this MUMPS version" >&2
  exit 2
fi
printf '%s  %s\n' 652d28a91c7ff886b4a5ea122df4e5d014bdb2eba0545e581be4d8fa50c0ff19 "$archive" | sha256sum -c
tar -xzf "$archive"
cd MUMPS_5.9.2
cp Make.inc/Makefile.inc.generic Makefile.inc
cat >> Makefile.inc <<CONFIG
CC = gcc
FC = gfortran
FL = \$(FC)
INCPAR = -I$MPI_ROOT/include
ORDERINGSF = -Dpord -Dmetis
ORDERINGSC = \$(ORDERINGSF)
IMETIS = -I$METIS_ROOT/include
LMETIS = $METIS_ROOT/lib/libmetis.so
OPTF = -O3 -fopenmp -fallow-argument-mismatch
OPTC = -O3 -fopenmp -I.
OPTL = -fopenmp
CONFIG
make -j "${BUILD_JOBS:-8}" prerequisites
make -C src -j "${BUILD_JOBS:-8}" d
make -C src -j "${BUILD_JOBS:-8}" z
