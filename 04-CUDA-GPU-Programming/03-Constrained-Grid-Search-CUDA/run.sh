#!/bin/bash
set -e  # Exit immediately if a command fails

# Compilers and flags (from Makefile)
NVCC=nvcc
CUDAFLAGS="-O2 -std=c++17 -lineinfo -res-usage -src-in-ptx"

# CUDA source files
CUDA_FILES=("problem3-a.cu" "problem3-b.cu" "problem3-c.cu" "problem3-d.cu")

echo "Compiling and running Problem 3 CUDA solutions..."
echo ""

# --- Compile all CUDA versions silently ---
for file in "${CUDA_FILES[@]}"; do
    exe="${file%.cu}.out"
    echo ">>> Compiling $file -> $exe"
    $NVCC $CUDAFLAGS -diag-suppress=177 "$file" -o "$exe" > /dev/null 2>&1
done

echo ""
echo "Running all compiled CUDA programs..."
echo ""

# --- Run CUDA versions sequentially ---
for file in "${CUDA_FILES[@]}"; do
    exe="${file%.cu}.out"
    echo ">>> Running $exe"
    ./"$exe"
    echo ""
    echo ""
done

