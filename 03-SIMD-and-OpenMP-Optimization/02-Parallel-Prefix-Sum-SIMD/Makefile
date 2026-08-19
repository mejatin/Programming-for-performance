# Compiler
CXX := g++-11

# Flags extracted from the original Makefile for problem2
# This combines the original CXXFLAGS and the rule-specific -O2
CXXFLAGS := -std=c++17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -fcf-protection=none -O2

# Source and output definitions
SRC := 251110038-prob2.cpp
BIN_DIR := ./bin
# The original makefile used .out, so we will be consistent
TARGET := $(BIN_DIR)/251110038-prob2.out

# Default target
.DEFAULT_TARGET: all
.PHONY: all
all: $(TARGET)

# Rule to create the binary
# It depends on the source file and (as an order-only) the bin directory
$(TARGET): $(SRC) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

# Rule to create the bin directory if it doesn't exist
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Clean up
.PHONY: clean
clean:
	rm -rf $(BIN_DIR)
