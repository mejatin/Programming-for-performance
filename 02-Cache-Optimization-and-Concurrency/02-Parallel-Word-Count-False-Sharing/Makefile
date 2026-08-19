CXX = g++
CXXFLAGS = -std=c++17 -Wall
LDFLAGS = -pthread
SRCS = 251110038-prob2.cpp
TARGET = prob2

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)