#!/bin/bash
set -e  # Exit immediately if a command fails

# Compiler and flags
NVCC=nvcc
CUDAFLAGS="-O2 -std=c++17 -lineinfo -res-usage -src-in-ptx"

# Files to compile and run
FILES=("prob1_a.cu" "prob1_b.cu" "prob1_c.cu" "prob1_d.cu")

echo "=============================="
echo "Compiling and running Problem 1 solutions..."
echo ""

# Compile each file silently (suppress warnings and info)
for file in "${FILES[@]}"; do
    exe="${file%.cu}.out"
    echo ">>> Compiling $file -> $exe"
    $NVCC $CUDAFLAGS -diag-suppress=177 "$file" -o "$exe" > /dev/null 2>&1
done

echo ""
echo "Running all compiled programs with Nsight Systems profiling..."
echo ""

# Run executables in sequence under nsys (suppress warnings)
for file in "${FILES[@]}"; do
    exe="${file%.cu}.out"
    echo ">>> Profiling $exe"
    
    # Run Nsight Systems profiler while hiding warnings
    nsys profile --stats=true --force-overwrite=true -o "${exe}_profile" ./"$exe" 2>/dev/null
    
    echo ""
    echo "Profile saved as ${exe}_profile.qdrep and ${exe}_profile.sqlite"
    echo ""
    echo ""
    echo ""
    echo ""
    echo ""
done


