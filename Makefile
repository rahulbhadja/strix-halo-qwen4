CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -pthread -Isrc
LDFLAGS  ?= -ldl

BUILD_DIR := build
HEADERS   := $(wildcard src/*.hpp)

.PHONY: all server cli clean test

all: server cli

server: $(BUILD_DIR)/halo_server
cli: $(BUILD_DIR)/halo_cli

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/halo_server: src/server.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/server.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/halo_cli: src/main_mtp.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main_mtp.cpp -o $@ $(LDFLAGS)

test:
	python3 tests/test_api.py --url $${HALO_URL:-http://127.0.0.1:9933}

clean:
	rm -rf $(BUILD_DIR)
