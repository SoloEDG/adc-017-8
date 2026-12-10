CXX ?= c++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
PYTHON ?= python3
ifeq ($(shell uname),Darwin)
  SUFFIX := dylib
  SAN_LIB := $(shell $(CXX) -print-file-name=libclang_rt.asan_osx_dynamic.dylib)
  SAN_ENV := DYLD_INSERT_LIBRARIES=$(SAN_LIB)
else
  SUFFIX := so
  SAN_LIB := $(shell $(CXX) -print-file-name=libasan.so)
  SAN_ENV := LD_PRELOAD=$(SAN_LIB)
endif
LIB := build/libctc.$(SUFFIX)

.PHONY: check bench sanitize resume-verify
$(LIB): native/ctc.cpp native/ctc.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC -shared native/ctc.cpp -o $@
check: $(LIB)
	$(PYTHON) -m unittest discover -s tests -v
bench: $(LIB)
	$(PYTHON) benchmark.py
resume-verify: $(LIB)
	$(PYTHON) verify_resume.py
sanitize:
	mkdir -p build
	$(CXX) -std=c++20 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fPIC -shared native/ctc.cpp -o build/libctc-sanitize.$(SUFFIX)
	ASAN_OPTIONS=detect_leaks=0 $(SAN_ENV) ALIGNLAB_CTC_LIB=build/libctc-sanitize.$(SUFFIX) $(PYTHON) -m unittest discover -s tests -p test_kernel.py -v
