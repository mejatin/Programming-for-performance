#!/bin/bash
set -e  # Exit immediately if a command fails

# Compiler and flags (same as in Makefile)
CC=gcc
CFLAGS="-O2 -std=c17 -D_POSIX_C_SOURCE=199309L"

# C source file
C_FILE="problem3-v0.c"

echo "Compiling and running Problem 3 CPU solution..."
echo ""

# --- Compile the CPU (C) version ---
exe_c="${C_FILE%.c}.out"
echo ">>> Compiling $C_FILE -> $exe_c"
$CC $CFLAGS "$C_FILE" -o "$exe_c" > /dev/null 2>&1

echo ""
echo "Running compiled CPU program..."
echo ""

# --- Run the compiled executable ---
echo ">>> Running $exe_c"
./"$exe_c"
echo ""
echo "Execution complete."

