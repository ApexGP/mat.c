NAME = main
OBJ = obj
BIN = bin
LIBDIR = lib
LIB = $(LIBDIR)/libmat.a

# MinGW ships gcc.exe without a cc.exe alias; keep explicit CC=... overrides.
ifeq ($(origin CC),default)
ifeq ($(OS),Windows_NT)
CC := gcc
endif
endif

# Parallel build by default (override with `make -jN` or `make JOBS=N`).
# Skipped when `clean` is in the same invocation to avoid clean/build races.
ifeq ($(origin JOBS), undefined)
JOBS := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
endif
ifeq ($(filter -j% --jobserver%,$(MAKEFLAGS)),)
ifeq ($(filter clean,$(MAKECMDGOALS)),)
MAKEFLAGS += -j$(JOBS)
endif
endif

EXTRA_CFLAGS ?=
CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
         -Imat/include -Imat/src -Ivendor/rng -Ivendor/timer
# Linux glibc hides POSIX APIs (clock_gettime, setenv) under strict -std=c11;
# do NOT define _POSIX_C_SOURCE on macOS, where it hides Darwin extensions
# (_SC_NPROCESSORS_ONLN, pthread_set_qos_class_self_np).
ifeq ($(shell uname -s),Linux)
CFLAGS += -D_POSIX_C_SOURCE=200809L
endif
CFLAGS += $(EXTRA_CFLAGS)
LDFLAGS =
LDLIBS = -pthread
ARFLAGS = rcs

EXE = $(BIN)/$(NAME)

APP_SRCS = main.c
LIB_SRCS = $(wildcard mat/src/*.c mat/src/*/*.c)
VENDOR_SRCS = $(wildcard vendor/rng/*.c)
BENCH_SRCS = $(filter-out benchmark/compare/%,$(wildcard benchmark/*.c benchmark/*/*.c))
COMPARE_SRC = benchmark/compare/bench_compare.c
COMPARE_BIN = $(BIN)/benchmark/compare/bench_compare
ifeq ($(shell uname -s),Darwin)
COMPARE_CFLAGS ?= -DMAT_COMPARE_ACCELERATE -DACCELERATE_NEW_LAPACK
COMPARE_LDLIBS ?= -framework Accelerate
else
COMPARE_CFLAGS ?=
COMPARE_LDLIBS ?=
endif
TEST_SRCS = $(wildcard tests/*.c)

APP_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(APP_SRCS))
LIB_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(LIB_SRCS))
VENDOR_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(VENDOR_SRCS))
BENCH_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(BENCH_SRCS))
BENCH_BINS = $(patsubst %.c,$(BIN)/%,$(BENCH_SRCS))
TEST_OBJS = $(patsubst tests/%.c,$(OBJ)/tests/%.o,$(TEST_SRCS))
TEST_BINS = $(patsubst tests/%.c,$(BIN)/%,$(TEST_SRCS))

SAN_CFLAGS = $(filter-out -O3,$(CFLAGS)) -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined
TSAN_CFLAGS = $(filter-out -O3,$(CFLAGS)) -O2 -g -fsanitize=thread

SAN_LIB_OBJS = $(patsubst %.c,$(OBJ)/san/%.o,$(LIB_SRCS) $(VENDOR_SRCS))
SAN_TEST_OBJS = $(patsubst %.c,$(OBJ)/san/%.o,$(TEST_SRCS))
SAN_TEST_BINS = $(patsubst tests/%.c,$(BIN)/san/%,$(TEST_SRCS))

TSAN_LIB_OBJS = $(patsubst %.c,$(OBJ)/tsan/%.o,$(LIB_SRCS) $(VENDOR_SRCS))
TSAN_TEST_OBJS = $(patsubst %.c,$(OBJ)/tsan/%.o,$(TEST_SRCS))
TSAN_TEST_BINS = $(patsubst tests/%.c,$(BIN)/tsan/%,$(TEST_SRCS))

OBJ_STAMP = $(OBJ)/.build-config
LIB_STAMP = $(LIBDIR)/.lib-config
BIN_STAMP = $(BIN)/.bin-config
COMPARE_STAMP = $(BIN)/.compare-config

DEPS = $(APP_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(VENDOR_OBJS:.o=.d) \
       $(BENCH_OBJS:.o=.d) $(TEST_OBJS:.o=.d) \
       $(SAN_LIB_OBJS:.o=.d) $(SAN_TEST_OBJS:.o=.d) \
       $(TSAN_LIB_OBJS:.o=.d) $(TSAN_TEST_OBJS:.o=.d) \
       $(OBJ)/benchmark/compare/bench_compare.d

all: $(EXE)

lib: $(LIB)

bench: $(BENCH_BINS)

bench-compare: $(COMPARE_BIN)
	@$(COMPARE_BIN) $(COMPARE_ARGS)

$(COMPARE_BIN): $(COMPARE_SRC) $(VENDOR_OBJS) $(LIB) $(COMPARE_STAMP)
	@mkdir -p $(@D) $(OBJ)/benchmark/compare
	$(CC) $(CFLAGS) $(COMPARE_CFLAGS) -MMD -MP -MF $(OBJ)/benchmark/compare/bench_compare.d $(COMPARE_SRC) $(VENDOR_OBJS) $(LIB) $(LDFLAGS) $(LDLIBS) $(COMPARE_LDLIBS) -lm -o $@

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do $$t || exit 1; done

sanitize: $(SAN_TEST_BINS)
	@for t in $(SAN_TEST_BINS); do $$t || exit 1; done

tsan: $(TSAN_TEST_BINS)
	@for t in $(TSAN_TEST_BINS); do $$t || exit 1; done

$(LIB): $(LIB_OBJS) $(LIB_STAMP)
	@mkdir -p $(@D)
	@rm -f $@
	$(AR) $(ARFLAGS) $@ $(LIB_OBJS)

$(EXE): $(APP_OBJS) $(VENDOR_OBJS) $(LIB) $(BIN_STAMP)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(filter %.o %.a,$^) $(LDLIBS) -o $@

$(BENCH_BINS): $(BIN)/%: $(OBJ)/%.o $(VENDOR_OBJS) $(LIB) $(BIN_STAMP)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(filter %.o %.a,$^) $(LDLIBS) -lm -o $@

$(TEST_BINS): $(BIN)/%: $(OBJ)/tests/%.o $(VENDOR_OBJS) $(LIB) $(BIN_STAMP)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(filter %.o %.a,$^) $(LDLIBS) -lm -o $@

# Track per-directory build configuration so switching flags, compilers, or
# OBJ/LIBDIR/BIN directories always rebuilds stale outputs (even within the
# same second on Make versions with one-second timestamp resolution).
quote = '$(subst ','"'"',$(1))'
obj_config = printf '%s\n' $(foreach v,CC CFLAGS SAN_CFLAGS TSAN_CFLAGS,$(call quote,$(v)=$($(v))))
lib_config = printf '%s\n' $(foreach v,OBJ CC CFLAGS AR ARFLAGS,$(call quote,$(v)=$($(v)))) $(call quote,LIB_OBJS=$(sort $(LIB_OBJS)))
bin_config = printf '%s\n' $(foreach v,OBJ LIBDIR CC CFLAGS SAN_CFLAGS TSAN_CFLAGS LDFLAGS LDLIBS,$(call quote,$(v)=$($(v))))
compare_config = printf '%s\n' $(foreach v,OBJ LIBDIR CC CFLAGS LDFLAGS LDLIBS COMPARE_CFLAGS COMPARE_LDLIBS,$(call quote,$(v)=$($(v))))

ifeq ($(filter clean,$(MAKECMDGOALS)),)
ifneq ($(shell $(obj_config) | cmp -s - $(call quote,$(OBJ_STAMP)) 2>/dev/null && echo match),match)
.PHONY: $(OBJ_STAMP)
endif
ifneq ($(shell $(lib_config) | cmp -s - $(call quote,$(LIB_STAMP)) 2>/dev/null && echo match),match)
.PHONY: $(LIB_STAMP)
endif
ifneq ($(shell $(bin_config) | cmp -s - $(call quote,$(BIN_STAMP)) 2>/dev/null && echo match),match)
.PHONY: $(BIN_STAMP)
endif
ifneq ($(shell $(compare_config) | cmp -s - $(call quote,$(COMPARE_STAMP)) 2>/dev/null && echo match),match)
.PHONY: $(COMPARE_STAMP)
endif
endif

$(OBJ_STAMP):
	@mkdir -p $(@D) && $(obj_config) > $@.tmp && mv $@.tmp $@

$(LIB_STAMP):
	@mkdir -p $(@D) && $(lib_config) > $@.tmp && mv $@.tmp $@

$(BIN_STAMP):
	@mkdir -p $(@D) && $(bin_config) > $@.tmp && mv $@.tmp $@

$(COMPARE_STAMP):
	@mkdir -p $(@D) && $(compare_config) > $@.tmp && mv $@.tmp $@

$(OBJ)/%.o: %.c $(OBJ_STAMP)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< -c -MMD -MP -o $@

$(BIN)/san/%: $(OBJ)/san/tests/%.o $(SAN_LIB_OBJS) $(BIN_STAMP)
	@mkdir -p $(@D)
	$(CC) $(SAN_CFLAGS) $(LDFLAGS) $(filter %.o %.a,$^) $(LDLIBS) -lm -o $@

$(OBJ)/san/%.o: %.c $(OBJ_STAMP)
	@mkdir -p $(@D)
	$(CC) $(SAN_CFLAGS) $< -c -MMD -MP -o $@

$(BIN)/tsan/%: $(OBJ)/tsan/tests/%.o $(TSAN_LIB_OBJS) $(BIN_STAMP)
	@mkdir -p $(@D)
	$(CC) $(TSAN_CFLAGS) $(LDFLAGS) $(filter %.o %.a,$^) $(LDLIBS) -lm -o $@

$(OBJ)/tsan/%.o: %.c $(OBJ_STAMP)
	@mkdir -p $(@D)
	$(CC) $(TSAN_CFLAGS) $< -c -MMD -MP -o $@

run: $(EXE)
	@$(EXE)

hot:
ifeq ($(OS),Windows_NT)
	@watchexec -c -r -e c,h --shell=none -- $(MAKE) run
else
	@find . -type f \( -name '*.c' -o -name '*.h' \) \
		-not -path './$(OBJ)/*' -not -path './$(BIN)/*' \
		-not -path './$(LIBDIR)/*' | entr -c $(MAKE) run
endif

clean:
	@rm -rf $(BIN) $(OBJ) $(LIBDIR)

# Generate compile_commands.json via Bear for clangd/clang-tidy.
# Windows: without CMake, run this target inside an MSYS2 (UCRT64) shell
# (launch with `ucrt64` from PowerShell), e.g. `make cdb CC=gcc AR=ar`.
cdb:
	@bear -- $(MAKE) -B all bench $(TEST_BINS)

-include $(DEPS)

.PHONY: all lib bench bench-compare test sanitize tsan run hot clean cdb
.SECONDARY: $(APP_OBJS) $(LIB_OBJS) $(VENDOR_OBJS) $(BENCH_OBJS) $(TEST_OBJS) \
            $(SAN_LIB_OBJS) $(SAN_TEST_OBJS) $(TSAN_LIB_OBJS) $(TSAN_TEST_OBJS)
