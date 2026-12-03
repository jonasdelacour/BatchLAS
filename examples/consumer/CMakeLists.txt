# A STANDALONE consumer of an installed BatchLAS.
#
# This project is deliberately NOT add_subdirectory()'d into the BatchLAS build:
# it has its own project() and finds BatchLAS the way an outside team would, via
# find_package(BatchLAS CONFIG REQUIRED) against an install prefix. That is the
# whole point -- everything it needs must come out of the installed package, so
# a packaging regression fails here instead of in someone's evaluation.
#
# Configure it like this (see README.md for why each line is load-bearing):
#
#   cmake -S examples/consumer -B build-consumer \
#         -DCMAKE_CXX_COMPILER=/opt/dpcpp-cuda/bin/clang++ \
#         -DCMAKE_PREFIX_PATH=<batchlas-install-prefix>
#   cmake --build build-consumer
#   LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib:<prefix>/lib ./build-consumer/hello_batched_gemm
#
# consumer_test.sh (one directory up) does exactly that, from CTest.

cmake_minimum_required(VERSION 3.21)
project(batchlas_consumer CXX)

# C++20 is the floor of the public headers; -DCMAKE_CXX_STANDARD=23 builds the consumer as C++23.
# BATCHLAS_CONSUMER_STD_FLAG=-std=c++23 instead puts the flag on the target with no
# CMAKE_CXX_STANDARD, as projects that pass -std by hand do: the package must not add a second one
# (acpp rejects two). The ci.yml acpp-cuda-consumer job builds both ways.
set(BATCHLAS_CONSUMER_STD_FLAG "" CACHE STRING "A -std flag for the target instead of CMAKE_CXX_STANDARD")
if(NOT DEFINED CMAKE_CXX_STANDARD AND NOT BATCHLAS_CONSUMER_STD_FLAG)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1.0 accepts every 1.x install from 1.0.0 up (SameMajorVersion) and refuses 0.x and 2.x.
# consumer_test.sh configures this again asking for 0.99, 1.1 and 2.0 and requires find_package
# to refuse all three.
set(BATCHLAS_CONSUMER_REQUIRE_VERSION 1.0 CACHE STRING "Version passed to find_package(BatchLAS)")
find_package(BatchLAS ${BATCHLAS_CONSUMER_REQUIRE_VERSION} CONFIG REQUIRED)
message(STATUS "BatchLAS package version ${BatchLAS_VERSION} (${BatchLAS_DIR})")

add_executable(hello_batched_gemm main.cc)
target_link_libraries(hello_batched_gemm PRIVATE BatchLAS::batchlas)
if(BATCHLAS_CONSUMER_STD_FLAG)
    target_compile_options(hello_batched_gemm PRIVATE ${BATCHLAS_CONSUMER_STD_FLAG})
endif()

# BatchLAS's SYCL compile/link flags are build-tree-only ($<BUILD_INTERFACE:>),
# so a consumer that submits its own kernels has to ask for them itself. The
# package names them for the implementation it was built with (-fsycl for DPC++,
# --acpp-targets=... for AdaptiveCpp; BatchLAS_SYCL_IMPL says which). This
# example submits none -- it only calls into the library -- and compiles clean
# without them, but they are on by default because that is the recipe a real
# consumer needs, and because it keeps this example honest about the SYCL
# runtime being on the link line.
option(BATCHLAS_CONSUMER_USE_SYCL_FLAGS
    "Compile and link the example with BatchLAS_SYCL_COMPILE_OPTIONS / BatchLAS_SYCL_LINK_OPTIONS" ON)
if(BATCHLAS_CONSUMER_USE_SYCL_FLAGS)
    message(STATUS "BatchLAS ${BatchLAS_SYCL_IMPL}: SYCL flags ${BatchLAS_SYCL_COMPILE_OPTIONS}")
    target_compile_options(hello_batched_gemm PRIVATE ${BatchLAS_SYCL_COMPILE_OPTIONS})
    target_link_options(hello_batched_gemm PRIVATE ${BatchLAS_SYCL_LINK_OPTIONS})
endif()

# The include-root squatting guard. decoy_include/ holds three headers named
# blas/enums.hh, util/workspace.hh and internal/ormqr_blocked.hh, placed where a
# consumer's own headers go, i.e. AHEAD of anything an imported target propagates
# (a target's own include dirs are ordered before propagated ones, and imported
# targets propagate theirs as -isystem). Each is an #error, so reaching any of
# them fails the build with a named sentinel.
#
# BatchLAS' public headers live under include/batchlas/ and are spelled
# <batchlas/...>, so this build succeeds. consumer_test.sh builds the example a
# second time with this ON and FAILS if a sentinel fires. It stays off by
# default so the primary build stays a plain, copyable example.
option(BATCHLAS_CONSUMER_DECOY "Put colliding blas/, util/ and internal/ headers on the include path" OFF)
if(BATCHLAS_CONSUMER_DECOY)
    target_include_directories(hello_batched_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/decoy_include")
endif()
