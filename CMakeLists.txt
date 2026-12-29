cmake_minimum_required(VERSION 3.17)

include(cmake/BatchLASCompilerBootstrap.cmake)

project(BatchLAS VERSION 2.0.1 LANGUAGES CXX)
include(cmake/BatchLASVersion.cmake)

include(cmake/BatchLASTmpdir.cmake)
include(cmake/BatchLASCcache.cmake)
include(cmake/BatchLASOptions.cmake)
if(BATCHLAS_SYCL_IMPL_ACPP)
    include(cmake/BatchLASSyclAcpp.cmake)
else()
    include(cmake/BatchLASDetectSYCL.cmake)
endif()
include(cmake/BatchLASDependencies.cmake)
include(cmake/BatchLASGeneratedHeaders.cmake)
include(cmake/BatchLASTargetHelpers.cmake)
include(cmake/BatchLASPackaging.cmake)
include(cmake/BatchLASDocs.cmake)

add_subdirectory(src)
include(cmake/BatchLASVerify.cmake)

if(BATCHLAS_BUILD_TESTS)
    enable_testing()
    # Before tests/ and python/: both register GPU tests with its helpers.
    include(tests/cmake/BatchLASTestGpus.cmake)
    add_subdirectory(tests)
endif()

if(BATCHLAS_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(BATCHLAS_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if(BATCHLAS_BUILD_DOCS)
    batchlas_add_docs_target()
endif()

batchlas_install_package()
