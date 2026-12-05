HIPCC ?= hipcc

.PHONY: all
all: mega.so

mega.so: mega.hip tiles.hpp shared_expert.hpp w4a8_intrinsics.h
	$(HIPCC) --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -x hip mega.hip -o $@
