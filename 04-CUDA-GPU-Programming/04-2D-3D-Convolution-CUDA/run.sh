#!/bin/bash
set -e  # Exit immediately if a command fails

# Compiler and flags (from Makefile: problem4)
NVCC=nvcc
CUDAFLAGS="-O2 -std=c++17 -arch=sm_80 -lineinfo -res-usage -src-in-ptx"

# Source and executable names
SRC="prob4.cu"
EXE="${SRC%.cu}.out"


echo "Compiling and running Problem 4..."
echo ""

# Compile silently (suppress warnings + ptxas info)
echo ">>> Compiling $SRC -> $EXE"
$NVCC $CUDAFLAGS -diag-suppress=177 "$SRC" -o "$EXE" > /dev/null 2>&1

echo "Running compiled program..."
echo ""

# Run executable
echo ">>> Running $EXE"
echo ""
./"$EXE"
echo ""
