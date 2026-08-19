CXX = g++
CXXFLAGS = -std=c++17 -Wall
LDFLAGS = -pthread
SRCS = 251110038-prob3.cpp
TARGET = prob3

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)