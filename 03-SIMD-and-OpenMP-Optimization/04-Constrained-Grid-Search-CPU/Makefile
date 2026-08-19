# Set the C compiler
CC = gcc

# Preprocessing flags (empty as original)
CPPFLAGS =

# C compiler flags
CFLAGS = -std=c17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fcf-protection=none

# Default target
.DEFAULT_GOAL := all

# Build all
all: 251110038-prob4-v1 251110038-prob4-v2

# Rule for building 251110038-prob4-v1
251110038-prob4-v1: 251110038-prob4-v1.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 $< -o $@ -lm

# Rule for building 251110038-prob4-v2
251110038-prob4-v2: 251110038-prob4-v2.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 $< -o $@ -lm

# Clean build artifacts
.PHONY: clean
clean:
	rm -f 251110038-prob4-v1 251110038-prob4-v2 *.s *.vect

