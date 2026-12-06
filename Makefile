PYTHON ?= python3
CXXFLAGS ?= -O3
OPENMP_FLAGS ?= -fopenmp

.PHONY: all test

all: paired_reranking/topk.so

test: all
	$(PYTHON) -m unittest discover -s tests -v

paired_reranking/topk.so: paired_reranking/topk.cpp
	$(CXX) -std=c++17 -fPIC -shared $(CXXFLAGS) $(OPENMP_FLAGS) $< -o $@
