# Compiler
CXX=g++-11

# Preprocessing flags
CPPFLAGS=

# C++ compilation flags from the original Makefile for problem3
CXXFLAGS=-std=c++17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -fcf-protection=none

# Libraries needed for linking
LIBS=-pthread

# Source file
SRC=251110038-prob3.cpp

# Output directory
BIN_DIR=bin

# Target executable path
TARGET=$(BIN_DIR)/$(patsubst %.cpp,%.out,$(SRC))

# Default target is 'all'
.DEFAULT_TARGET: all
all: $(TARGET)

# Rule to build the target executable
# $@ is the target name (e.g., bin/problem3.out)
# $< is the first prerequisite (e.g., problem3.cpp)
$(TARGET): $(SRC)
	@# Create the bin directory if it doesn't exist
	@mkdir -p $(BIN_DIR)
	@# Compile the source file into the target executable
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 $< -o $@ $(LIBS)
# 	@echo "Compilation finished. Executable is at $(TARGET)"

# The 'clean' target is not a file, so it should always be run.
.PHONY: clean
clean:
	@# Remove the bin directory and its contents
	rm -rf $(BIN_DIR)
	@echo "Cleaned up the build directory."
