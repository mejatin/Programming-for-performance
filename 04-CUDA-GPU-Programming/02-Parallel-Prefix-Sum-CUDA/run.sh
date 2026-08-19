#!/bin/bash
set -e  # Exit immediately if a command fails

# Compiler and flags
NVCC=nvcc
CUDAFLAGS="-O2 -std=c++17 -lineinfo -res-usage -src-in-ptx"

# Source and executable
SRC="problem2.cu"
EXE="${SRC%.cu}.out"

echo "Compiling and running $SRC..."
echo ""

# Compile silently (suppress warnings and info)
$NVCC $CUDAFLAGS -diag-suppress=177 "$SRC" -o "$EXE" > /dev/null 2>&1

echo ">>> Running $EXE"
echo ""
./"$EXE"
echo ""
