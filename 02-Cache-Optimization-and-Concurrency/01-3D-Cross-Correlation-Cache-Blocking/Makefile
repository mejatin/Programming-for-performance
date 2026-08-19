CXX = g++
CXXFLAGS = -std=c++17 -Wall
LDLIBS = -lpapi
SRCS = 251110038-prob1.cpp
TARGET = prob1

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDLIBS)

clean:
	rm -f $(TARGET)
