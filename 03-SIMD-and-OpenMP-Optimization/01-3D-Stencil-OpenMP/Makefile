# Compiler and flags
CXX := g++-11
CXXFLAGS := -std=c++17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -fcf-protection=none -O3

# Directories
SRC_DIR := .
BIN_DIR := ./bin

# Source files
SRCS := $(SRC_DIR)/I_and_J_tiled_and_parallelized_and_k_parallelized.cpp \
        $(SRC_DIR)/loop_tiling.cpp \
        $(SRC_DIR)/openmp_and_tiling.cpp \
        $(SRC_DIR)/openMp_on_scalar.cpp \
        $(SRC_DIR)/251110038-prob1.cpp

# Executable names
BINS := $(BIN_DIR)/I_and_J_tiled_and_parallelized_and_k_parallelized \
        $(BIN_DIR)/loop_tiling \
        $(BIN_DIR)/openmp_and_tiling \
        $(BIN_DIR)/openMp_on_scalar \
        $(BIN_DIR)/251110038-prob1

# Default target
all: $(BIN_DIR) $(BINS)

# Rule to build each .cpp file into its corresponding binary
$(BIN_DIR)/%: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

# Create bin directory if it doesn't exist
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Clean up binaries
clean:
	rm -rf $(BIN_DIR)

# Phony targets
.PHONY: all clean

