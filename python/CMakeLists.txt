cmake_minimum_required(VERSION 3.18)
project(psvr_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# FLOATING-POINT CONTRACTION: -ffp-contract=off for EVERY target.
#
# This is a determinism requirement of the standalone core (core_smo_types.h),
# set HERE and not left to the caller or to CXXFLAGS. It is placed before any
# target is declared, via add_compile_options() (directory scope), so every
# target created below -- the core library, the extension module, the optional
# driver -- inherits it, and it follows CMAKE_CXX_FLAGS on the command line so
# a user's flags cannot override it for GCC/Clang (last one wins).
#
# WHY NOT RELY ON fp_contraction_is_off(): on baseline x86-64 there is no FMA
# instruction to fuse, so that probe returns true whether or not the flag was
# passed. It cannot detect the flag's absence there, so it is NOT a safety net
# for this build. arm64 always has FMA; that is where a missing flag changes
# results, and where this line matters. The probe only becomes informative
# when the target has FMA (build_info()["fp_probe_informative"]).
#
# Verify from the build log, not from this file: every compile line must
# contain -ffp-contract=off (DESIGN.md has the one-liner).
# ---------------------------------------------------------------------------
if(MSVC)
  # UNVERIFIED analogue (no MSVC build has been run).
  add_compile_options(/fp:precise)
else()
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-ffp-contract=off PSVR_HAS_FFP_CONTRACT_OFF)
  if(NOT PSVR_HAS_FFP_CONTRACT_OFF)
    message(FATAL_ERROR
      "Compiler does not accept -ffp-contract=off; the standalone core's "
      "determinism contract cannot be met. Refusing to build.")
  endif()
  add_compile_options(-ffp-contract=off -fno-fast-math)
endif()

# LTO could re-optimise across translation units at link time; keep the
# per-TU flags authoritative.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

# The core is NOT copied or vendored: it is compiled from ../src in place.
# Glob core_*.cpp only -- src/ also holds Rcpp bindings and stale *.o files.
set(PSVR_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src" CACHE PATH
    "Directory holding core_*.cpp / core_*.h")
file(GLOB PSVR_CORE_SOURCES CONFIGURE_DEPENDS "${PSVR_CORE_DIR}/core_*.cpp")
if(NOT PSVR_CORE_SOURCES)
  message(FATAL_ERROR "No core_*.cpp under ${PSVR_CORE_DIR}")
endif()

add_library(psvr_core STATIC ${PSVR_CORE_SOURCES})
target_include_directories(psvr_core PUBLIC "${PSVR_CORE_DIR}")
target_compile_definitions(psvr_core PUBLIC PSVR_STANDALONE_BUILD)

option(PSVR_BUILD_DRIVER "Build the standalone C++ SMO driver (test tool)" OFF)
if(PSVR_BUILD_DRIVER)
  add_executable(psvr_smo_driver tools/smo_driver.cpp)
  target_link_libraries(psvr_smo_driver PRIVATE psvr_core)
endif()

option(PSVR_BUILD_MODULE "Build the Python extension" ON)
if(PSVR_BUILD_MODULE)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  # NO_EXTRAS: no LTO, no symbol stripping from pybind11's defaults.
  pybind11_add_module(_core NO_EXTRAS binding/_core.cpp)
  target_link_libraries(_core PRIVATE psvr_core)
  install(TARGETS _core DESTINATION psvr)
endif()
