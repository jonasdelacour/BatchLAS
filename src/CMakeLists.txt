# Partition the library into small, independent chunks (OBJECT libs)
# to speed up incremental compilation.
add_library(batchlas_core_obj OBJECT
    csr_generators.cc
    linalg-impl.hh
    matrix.cc
    #util/sycl-util-impl.cc
)
add_library(batchlas_backends_obj OBJECT)
# Flat kernel selection: src/select/*.cc, the tuned-tables TU and every src/ops/<op>/<op>.cc. Compiled
# unconditionally; the vendor calls inside are `if constexpr`-gated on the BATCHLAS_HAS_* macros.
add_library(batchlas_selection_obj OBJECT)
# These carry the VENDOR wrapper TUs, so they exist only when that family's TUs
# are compiled: an OBJECT library with no sources is a hard CMake error. The CUDA
# set is all-or-nothing (BATCHLAS_HAS_CUDA_VENDOR_TUS, BatchLASDependencies.cmake).
if(BATCHLAS_HAS_CUDA_VENDOR_TUS)
    add_library(batchlas_backends_cuda_obj OBJECT)
endif()
if(BATCHLAS_HAS_ROCM_BACKEND AND (BATCHLAS_HAS_ROCBLAS OR BATCHLAS_HAS_ROCSOLVER OR BATCHLAS_HAS_ROCSPARSE))
    add_library(batchlas_backends_rocm_obj OBJECT)
endif()
add_library(batchlas_extensions_eigen_obj OBJECT)
add_library(batchlas_extensions_factorization_obj OBJECT)
add_library(batchlas_extensions_tridiag_obj OBJECT)
add_library(batchlas_extensions_sytrd_obj OBJECT)
add_library(batchlas_extensions_latrd_obj OBJECT)
add_library(batchlas_extensions_stedc_obj OBJECT)
add_library(batchlas_extensions_cta_obj OBJECT)
add_library(batchlas_extensions_posv_obj OBJECT)
add_library(batchlas_extensions_gesv_obj OBJECT)
add_library(batchlas_extensions_level3_obj OBJECT)
add_library(batchlas_util_obj OBJECT)
add_library(batchlas_extra_obj OBJECT)
# src/ops/CMakeLists.txt target_sources()s the native BLAS kernels into this, so the
# generated dummy TU it used to carry was a second object compiled for nothing.
add_library(batchlas_sycl_obj OBJECT)

set(BATCHLAS_OBJECT_LIBS
    batchlas_core_obj
    batchlas_backends_obj
    batchlas_selection_obj
    batchlas_extensions_eigen_obj
    batchlas_extensions_factorization_obj
    batchlas_extensions_tridiag_obj
    batchlas_extensions_sytrd_obj
    batchlas_extensions_latrd_obj
    batchlas_extensions_stedc_obj
    batchlas_extensions_cta_obj
    batchlas_extensions_posv_obj
    batchlas_extensions_gesv_obj
    batchlas_extensions_level3_obj
    batchlas_util_obj
    batchlas_extra_obj
    batchlas_sycl_obj
)
# GPU-only device-code clusters: compiled and device-linked without the CPU SYCL target. A
# vendor-free host runs the cta, level3, posv and gesv kernels (BATCHLAS_HAS_HOST_NATIVE,
# src/select/vendor.hh native_backend), so there all four keep their CPU images; only
# vendor-free builds pay that link time (posv/gesv tiny-tier CPU AOT is the long pole).
set(BATCHLAS_NO_CPU_OBJECT_LIBS "")
# The component (.so) of each such library device-links with the same targets as its objects.
set(_batchlas_host_native_no_cpu "")
if(NOT BATCHLAS_HAS_HOST_NATIVE)
    list(APPEND BATCHLAS_NO_CPU_OBJECT_LIBS batchlas_extensions_posv_obj batchlas_extensions_gesv_obj
         batchlas_extensions_cta_obj batchlas_extensions_level3_obj)
    set(_batchlas_host_native_no_cpu NO_CPU_TARGETS)
endif()

if(TARGET batchlas_backends_cuda_obj)
    list(APPEND BATCHLAS_OBJECT_LIBS batchlas_backends_cuda_obj)
endif()

if(TARGET batchlas_backends_rocm_obj)
    list(APPEND BATCHLAS_OBJECT_LIBS batchlas_backends_rocm_obj)
endif()

set_target_properties(
    ${BATCHLAS_OBJECT_LIBS}
    PROPERTIES POSITION_INDEPENDENT_CODE ON
)

# The tiny tiers fully unroll an n x n step; above LLVM's default pragma threshold the
# unroll is declined and rA[] leaves the register file. evidence: docs/perf/lu.md#the-column-bucket
# DPC++ only: the acpp JIT never sees stage-1 -mllvm options (BATCHLAS_UNROLL_FULL covers it).
if(NOT BATCHLAS_SYCL_IMPL_ACPP)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/getrf/kernels/getrf_tiny.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/trsm/kernels/trsm_sg_left.cc
        # complex<float> 8x8 tile MACs of the triangular kernels (herk/her2k, complex syrk/syr2k)
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/syrk/syrk.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/syr2k/syr2k.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/herk/herk.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/her2k/her2k.cc
        PROPERTIES COMPILE_OPTIONS "-mllvm;-pragma-unroll-threshold=262144")
    # posv and gesv: every TU but the dispatch is a generated tiny-kernel shard (src/ops/CMakeLists.txt).
    target_compile_options(batchlas_extensions_posv_obj PRIVATE "SHELL:-mllvm -pragma-unroll-threshold=262144")
    target_compile_options(batchlas_extensions_gesv_obj PRIVATE "SHELL:-mllvm -pragma-unroll-threshold=262144")
    # The register-tiled gemm body calls its stage lambdas through gemm-components_v2.hh's kloop, so
    # SemaSYCL force-inlines the whole body at stage 1; the tuned kernel kept it inlinehint (it called
    # a local lambda directly). Off for the reg shards keeps their SASS. evidence: potri_cta.cc
    set_source_files_properties(
        ${PROJECT_BINARY_DIR}/generated/gemm/gemm_reg_0.cc
        ${PROJECT_BINARY_DIR}/generated/gemm/gemm_reg_1.cc
        PROPERTIES COMPILE_OPTIONS "-fno-sycl-force-inline-kernel-lambda")
    # potri_cta's kernel lambda calls no lambda directly since its device LA v2 port, so DPC++ would
    # force-inline it into the entry at stage 1; the hand-written kernel stayed a function of its own
    # until device link (SemaSYCL takes its first lambda callee as the body). Keep that schedule:
    # force-inlined, trti2's write-back moves (STS +8, total -5%) and fails the strict SASS gate.
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/potri/kernels/potri_cta.cc
        PROPERTIES COMPILE_OPTIONS "-fno-sycl-force-inline-kernel-lambda")
endif()

foreach(_obj ${BATCHLAS_OBJECT_LIBS})
    if(_obj IN_LIST BATCHLAS_NO_CPU_OBJECT_LIBS)
        batchlas_apply_object_options(${_obj} NO_CPU_TARGETS)
    else()
        batchlas_apply_object_options(${_obj})
    endif()
endforeach()

# ---------------------------------------------------------------------------
# WP3c BEGIN -- export header and hidden visibility (owned by the 3c change)
# ---------------------------------------------------------------------------
include(GenerateExportHeader)

# BATCHLAS_API is generated, not hand-written, so the one place that decides
# what "exported" means is CMake's own platform knowledge.
#
# WHY IT IS GENERATED AGAINST AN OBJECT LIBRARY. generate_export_header()
# returns with a warning for an INTERFACE library, and `batchlas` is INTERFACE
# in split mode -- so keying the header off the facade would silently produce
# nothing in the default build. The only thing the target contributes to the
# generated file is the `<target>_EXPORTS` macro the header tests, and on ELF
# BOTH arms of that test expand to __attribute__((visibility("default")))
# (CMake's _DO_SET_MACRO_VALUES, elseif(COMPILER_HAS_HIDDEN_VISIBILITY) branch:
# DEFINE_EXPORT and DEFINE_IMPORT are the same string). One generated header
# therefore serves split mode, monolithic mode and an external consumer
# identically, and batchlas_core_obj is simply the target that exists in every
# one of those configurations.
generate_export_header(batchlas_core_obj
    BASE_NAME BATCHLAS
    EXPORT_MACRO_NAME BATCHLAS_API
    EXPORT_FILE_NAME "${PROJECT_BINARY_DIR}/include/batchlas/export.hh"
)

# MONOLITHIC MODE ONLY, and that restriction is load-bearing rather than tidy.
# Measured on the 14 split .so in build/presets/dev-tests (before posv/gesv split out): 879 symbol
# references cross a component boundary, and four weak DATA objects
# (batchlas_kernel_trace::g_records, batchlas::QueueImpl::device_arrays and
# both guard variables) are defined in all 14 libraries and collapsed to one
# instance today only because they carry default visibility. Hiding them in
# SPLIT mode gives each .so its own copy of the kernel-trace vector and the
# per-device array cache -- a silent behavioural change with no undefined
# reference anywhere to point at it. Only once the objects are in ONE .so are
# those 879 references intra-library relocations and the four globals single.
#
# The properties emit exactly -fvisibility=hidden and
# -fvisibility-inlines-hidden for this compiler; they are used instead of raw
# flags so the same declaration also covers a future non-Clang host build.
if(BATCHLAS_MONOLITHIC_LIBRARY AND BATCHLAS_HIDDEN_VISIBILITY)
    set_target_properties(${BATCHLAS_OBJECT_LIBS} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
endif()
# ---------------------------------------------------------------------------
# WP3c END
# ---------------------------------------------------------------------------

# Add source files from subdirectories
add_subdirectory(backends)

# Flat kernel selection (src/select/). tuned/*.txt are
# embedded into one generated TU; the CONFIGURE_DEPENDS glob reconfigures when a table
# appears or disappears, DEPENDS regenerates when one changes.
file(GLOB BATCHLAS_TUNED_TABLES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tuned/*.txt")
set(BATCHLAS_TUNED_TABLES_CC "${PROJECT_BINARY_DIR}/generated/select/tuned_tables.cc")
add_custom_command(
    OUTPUT "${BATCHLAS_TUNED_TABLES_CC}"
    COMMAND "${CMAKE_COMMAND}"
            "-DTUNED_DIR=${PROJECT_SOURCE_DIR}/tuned"
            "-DOUT=${BATCHLAS_TUNED_TABLES_CC}"
            "-DSELECT_HH=${CMAKE_CURRENT_SOURCE_DIR}/select/select.hh"
            -P "${PROJECT_SOURCE_DIR}/cmake/BatchLASEmbedTables.cmake"
    DEPENDS ${BATCHLAS_TUNED_TABLES} "${PROJECT_SOURCE_DIR}/cmake/BatchLASEmbedTables.cmake"
    COMMENT "Embedding tuned selection tables"
    VERBATIM
)
target_sources(batchlas_selection_obj PRIVATE select/select.cc select/coverage.cc "${BATCHLAS_TUNED_TABLES_CC}")
# src/ops/<op>/<op>.cc: each holds its op's public entry points. Includes are root-based
# (<src/...>). ops/level3 holds headers the level-3 ops share (batch chunking, expand, fold).
target_sources(batchlas_selection_obj PRIVATE ops/potrf/potrf.cc ops/posv/posv.cc ops/trsm/trsm.cc ops/gemm/gemm.cc)
target_sources(batchlas_selection_obj PRIVATE ops/gemv/gemv.cc)
target_sources(batchlas_selection_obj PRIVATE ops/geqrf/geqrf.cc)
target_sources(batchlas_selection_obj PRIVATE ops/orgqr/orgqr.cc)
target_sources(batchlas_selection_obj PRIVATE ops/ormqr/ormqr.cc)
target_sources(batchlas_selection_obj PRIVATE ops/getrf/getrf.cc)
target_sources(batchlas_selection_obj PRIVATE ops/getrs/getrs.cc)
target_sources(batchlas_selection_obj PRIVATE ops/getri/getri.cc)
target_sources(batchlas_selection_obj PRIVATE ops/potrs/potrs.cc ops/potri/potri.cc)
target_sources(batchlas_selection_obj PRIVATE ops/potrs/kernels/potrs_trsm.cc ops/potri/kernels/potri_blocked.cc)
target_sources(batchlas_selection_obj PRIVATE ops/gesv/gesv.cc)
target_sources(batchlas_selection_obj PRIVATE ops/gesvd/gesvd.cc)
target_sources(batchlas_selection_obj PRIVATE ops/spmm/spmm.cc)
target_sources(batchlas_selection_obj PRIVATE ops/syev/syev.cc)
# The level-3 seven carry their own native kernels, and with a host netlib every native arm's
# can_run needs a GPU (select::natives_run_on), so they build GPU-only (BATCHLAS_NO_CPU_OBJECT_LIBS)
# in a library of their own: their CPU images were 590 of the backends link's 713 CPU-seconds and
# could never launch. A vendor-free host launches them, so there the library keeps its CPU image.
# evidence: docs/developer/agent-guide.md section 7 (Build Performance)
target_sources(batchlas_extensions_level3_obj PRIVATE ops/symm/symm.cc ops/hemm/hemm.cc ops/herk/herk.cc)
target_sources(batchlas_extensions_level3_obj PRIVATE ops/her2k/her2k.cc ops/syrk/syrk.cc ops/syr2k/syr2k.cc)
target_sources(batchlas_extensions_level3_obj PRIVATE ops/trmm/trmm.cc ops/symm/kernels/symm_mirror.cc)
target_sources(batchlas_selection_obj PRIVATE ops/sytrf/sytrf.cc ops/sytrs/sytrs.cc ops/sysv/sysv.cc)
target_sources(batchlas_selection_obj PRIVATE ops/sygst/sygst.cc ops/sygvd/sygvd.cc)
# The sygst Blocked/TwoSided and sygvd Compose drivers: host code over public routed ops, so they sit
# with the op .cc they came from (no device symbol; the diagonal kernel lives in src/ops/CMakeLists.txt).
target_sources(batchlas_selection_obj PRIVATE ops/sygst/kernels/sygst_blocked.cc ops/sygst/kernels/sygst_twosided.cc)
target_sources(batchlas_selection_obj PRIVATE ops/sygvd/kernels/sygvd_compose.cc)
add_subdirectory(ops)
add_subdirectory(util)

function(batchlas_configure_component target)
    set(options NO_CPU_TARGETS)
    cmake_parse_arguments(BATCHLAS_COMP "${options}" "" "" ${ARGN})
    # The device link must see the same -fsycl-targets the objects were
    # compiled with, or clang warns that the native_cpu image is missing.
    set(_sycl_options batchlas_sycl_options)
    if(BATCHLAS_COMP_NO_CPU_TARGETS AND BATCHLAS_SYCL_TARGETS_NO_CPU_STRING)
        set(_sycl_options batchlas_sycl_no_cpu_options)
    endif()
    target_include_directories(${target}
        PUBLIC
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
            # Every public header lives under include/batchlas/ in the source
            # tree and installs to <prefix>/include/batchlas/, so the only name
            # BatchLAS claims in a consumer's include root is `batchlas`.
            # The include root itself is therefore what we export.
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_features(${target} PUBLIC cxx_std_20)
    target_link_libraries(${target}
        PRIVATE
            batchlas_build_options
            batchlas_dep_options
            ${_sycl_options}
    )
    # SONAME discipline. Without these every install wrote a bare
    # libbatchlas_*.so whose DT_SONAME was the same bare name, so two versions
    # could not coexist in one prefix, no distribution could package it, and an
    # ABI break was indistinguishable from a rebuild. VERSION gives the real
    # file (libbatchlas_core.so.1.0.0), SOVERSION the DT_SONAME and the runtime
    # symlink (.so.1), and CMake adds the .so devel symlink itself.
    #
    # SOVERSION is the major: an ABI break covered by the 1.x promise bumps it,
    # and the package version file (SameMajorVersion, cmake/BatchLASPackaging.cmake)
    # draws the same line for find_package.
    set_target_properties(${target} PROPERTIES
        VERSION "${PROJECT_VERSION}"
        SOVERSION "${PROJECT_VERSION_MAJOR}"
    )
endfunction()

# ---------------------------------------------------------------------------
# One public library, or sixteen components. See BATCHLAS_MONOLITHIC_LIBRARY
# in cmake/BatchLASOptions.cmake for why the split is the DEV default and the
# merge is the RELEASE shape.
# ---------------------------------------------------------------------------
if(BATCHLAS_MONOLITHIC_LIBRARY)
    # Every object library, one device link. BATCHLAS_NO_CPU_OBJECT_LIBS are
    # built with batchlas_sycl_no_cpu_options while the others use
    # batchlas_sycl_options, so this merge puts objects with two different
    # -fsycl-targets sets into one sycl-post-link. MEASURED: it links. The
    # single `Linking CXX shared library libbatchlas.so` step took 575 s
    # (9m35s) on this box for a 273 MiB .so, single-threaded, out of an 11m38s
    # -j16 build of the whole target. That is the release cost; it is also why
    # BATCHLAS_MONOLITHIC_LIBRARY must never become the dev default.
    set(_batchlas_monolithic_objects "")
    foreach(_obj ${BATCHLAS_OBJECT_LIBS})
        list(APPEND _batchlas_monolithic_objects $<TARGET_OBJECTS:${_obj}>)
    endforeach()

    add_library(batchlas SHARED ${_batchlas_monolithic_objects})
    unset(_batchlas_monolithic_objects)

    # $<TARGET_OBJECTS:> carries objects only, never the object library's usage
    # requirements, so the monolithic target has to repeat exactly what every
    # component gets. Calling the same function is the point: an include
    # directory that differs between the two modes silently changes a
    # consumer's include path.
    batchlas_configure_component(batchlas)

    # The split-mode facade links batchlas_sycl_options INTERFACE and
    # batchlas_configure_component() links it PRIVATE; the union is PUBLIC.
    # Every flag in it is $<BUILD_INTERFACE:>-wrapped, so in-tree tests and
    # benchmarks still get -fsycl and external consumers still get nothing.
    target_link_libraries(batchlas INTERFACE batchlas_sycl_options)

    # No component targets exist in this mode: nothing to install beside
    # `batchlas`, and nothing to export.
    set(BATCHLAS_COMPONENT_TARGETS "")

    # tests/CMakeLists.txt links `batchlas_util` by name for util_span_tests and
    # util_vector_tests (NO_FACADE, so they deliberately avoid the whole
    # library). That target does not exist here and the failure would be a
    # configure error, not a link error. The alias keeps those two green; it
    # pulls in the whole .so, which for two tests is cheaper than a second
    # spelling of the same objects.
    add_library(batchlas_util ALIAS batchlas)
else()
# --- split mode: the 16 component .so, deliberately left unindented so the
# --- diff against the pre-BATCHLAS_MONOLITHIC_LIBRARY file stays readable.
add_library(batchlas_core SHARED
    $<TARGET_OBJECTS:batchlas_core_obj>
)
batchlas_configure_component(batchlas_core)

# batchlas_selection_obj rides in this component rather than getting a .so of its
# own: it is the public face of exactly these entry points, and a separate
# library would add an install target and an export entry for two dozen
# forwarding functions. The separation that matters is at TU level -- the
# definitions are not inside a vendor file -- not at library level.
add_library(batchlas_backends SHARED
    $<TARGET_OBJECTS:batchlas_backends_obj>
    $<TARGET_OBJECTS:batchlas_selection_obj>
)
batchlas_configure_component(batchlas_backends)

# INTERFACE, not SHARED: src/blas/ was never populated, so this used to compile
# a generated dummy TU and run a full SYCL device link to produce an 18 KB
# library exporting nothing but weak runtime shims that every other component
# also defines. INTERFACE keeps BatchLAS::batchlas_blas resolvable for anyone
# who already links it by name.
add_library(batchlas_blas INTERFACE)

add_library(batchlas_extensions_eigen SHARED
    $<TARGET_OBJECTS:batchlas_extensions_eigen_obj>
)
batchlas_configure_component(batchlas_extensions_eigen)

add_library(batchlas_extensions_factorization SHARED
    $<TARGET_OBJECTS:batchlas_extensions_factorization_obj>
)
batchlas_configure_component(batchlas_extensions_factorization)

# INTERFACE, as batchlas_blas: its four TUs redefined public syrk/syr2k/trmm/symm templates
# (three instantiated nothing, symm only ROCm, bypassing flat selection), so they are gone and
# BatchLAS::batchlas_extensions_symmetric stays resolvable for anyone linking it by name.
add_library(batchlas_extensions_symmetric INTERFACE)

add_library(batchlas_extensions_tridiag SHARED
    $<TARGET_OBJECTS:batchlas_extensions_tridiag_obj>
)
batchlas_configure_component(batchlas_extensions_tridiag)

add_library(batchlas_extensions_sytrd SHARED
    $<TARGET_OBJECTS:batchlas_extensions_sytrd_obj>
)
batchlas_configure_component(batchlas_extensions_sytrd)

add_library(batchlas_extensions_latrd SHARED
    $<TARGET_OBJECTS:batchlas_extensions_latrd_obj>
)
batchlas_configure_component(batchlas_extensions_latrd)

add_library(batchlas_extensions_stedc SHARED
    $<TARGET_OBJECTS:batchlas_extensions_stedc_obj>
)
batchlas_configure_component(batchlas_extensions_stedc)

add_library(batchlas_extensions_cta SHARED
    $<TARGET_OBJECTS:batchlas_extensions_cta_obj>
)
batchlas_configure_component(batchlas_extensions_cta ${_batchlas_host_native_no_cpu})

# src/ops/CMakeLists.txt, EXTENSIONS_POSV_SOURCES: one tiny-tier TU each, split from cta.
add_library(batchlas_extensions_posv SHARED
    $<TARGET_OBJECTS:batchlas_extensions_posv_obj>
)
batchlas_configure_component(batchlas_extensions_posv ${_batchlas_host_native_no_cpu})

add_library(batchlas_extensions_gesv SHARED
    $<TARGET_OBJECTS:batchlas_extensions_gesv_obj>
)
batchlas_configure_component(batchlas_extensions_gesv ${_batchlas_host_native_no_cpu})

# ops/{symm,hemm,herk,her2k,syrk,syr2k,trmm}.cc from backends and trsm's kernels from sycl (see above
# and src/ops/CMakeLists.txt): GPU-only unless BATCHLAS_HAS_HOST_NATIVE.
add_library(batchlas_extensions_level3 SHARED
    $<TARGET_OBJECTS:batchlas_extensions_level3_obj>
)
batchlas_configure_component(batchlas_extensions_level3 ${_batchlas_host_native_no_cpu})

add_library(batchlas_util SHARED
    $<TARGET_OBJECTS:batchlas_util_obj>
)
batchlas_configure_component(batchlas_util)

add_library(batchlas_extra SHARED
    $<TARGET_OBJECTS:batchlas_extra_obj>
)
batchlas_configure_component(batchlas_extra)

add_library(batchlas_sycl SHARED
    $<TARGET_OBJECTS:batchlas_sycl_obj>
)
batchlas_configure_component(batchlas_sycl)

set(BATCHLAS_COMPONENT_TARGETS
    batchlas_core
    batchlas_backends
    batchlas_blas
    batchlas_extensions_eigen
    batchlas_extensions_factorization
    batchlas_extensions_symmetric
    batchlas_extensions_tridiag
    batchlas_extensions_sytrd
    batchlas_extensions_latrd
    batchlas_extensions_stedc
    batchlas_extensions_cta
    batchlas_extensions_posv
    batchlas_extensions_gesv
    batchlas_extensions_level3
    batchlas_util
    batchlas_extra
    batchlas_sycl
)

if(TARGET batchlas_backends_cuda_obj)
    add_library(batchlas_backends_cuda SHARED
        $<TARGET_OBJECTS:batchlas_backends_cuda_obj>
    )
    batchlas_configure_component(batchlas_backends_cuda)
    list(APPEND BATCHLAS_COMPONENT_TARGETS batchlas_backends_cuda)
endif()

if(TARGET batchlas_backends_rocm_obj)
    add_library(batchlas_backends_rocm SHARED
        $<TARGET_OBJECTS:batchlas_backends_rocm_obj>
    )
    batchlas_configure_component(batchlas_backends_rocm)
    list(APPEND BATCHLAS_COMPONENT_TARGETS batchlas_backends_rocm)
endif()
endif()

# cmake/BatchLASPackaging.cmake needs this list and runs in the top-level scope,
# so hand it over rather than keeping a second hand-written copy of the same 18
# names in the packaging file (the two drifted apart once already).
set_property(GLOBAL PROPERTY BATCHLAS_COMPONENT_TARGETS "${BATCHLAS_COMPONENT_TARGETS}")

# Where the PRIVATE vendor links and the CUDA architecture properties land.
# In monolithic mode there is no batchlas_backends / batchlas_backends_cuda /
# batchlas_backends_rocm target and every one of them is `batchlas`; dropping
# any of these would either fail the link or, worse, re-export absolute -dev
# paths into the package interface (see the PRIVATE comments below).
if(BATCHLAS_MONOLITHIC_LIBRARY)
    set(_batchlas_backends_lib batchlas)
    set(_batchlas_backends_cuda_lib batchlas)
    set(_batchlas_backends_rocm_lib batchlas)
else()
    set(_batchlas_backends_lib batchlas_backends)
    set(_batchlas_backends_cuda_lib batchlas_backends_cuda)
    set(_batchlas_backends_rocm_lib batchlas_backends_rocm)
endif()


# Linked only when the library may call LAPACKE/CBLAS (BATCHLAS_HAS_LAPACKE/CBLAS: found AND
# vendor math allowed). A vendor-free build keeps the host device family but calls no netlib, so
# no libbatchlas*.so records DT_NEEDED on it; batchlas_verify (static, test-only) links it itself.
if(BATCHLAS_HAS_HOST_BACKEND AND BATCHLAS_HAS_LAPACKE AND BATCHLAS_HAS_CBLAS)
    # PRIVATE: these are absolute -dev symlink paths
    # (/usr/lib/x86_64-linux-gnu/liblapacke.so). PUBLIC put them verbatim into
    # the exported BatchLAS::batchlas_backends interface, so a consumer on a
    # runtime-only image failed with "No rule to make target
    # '.../liblapacke.so'" - a message that never mentions BatchLAS.
    # libbatchlas_backends.so already records DT_NEEDED on liblapacke.so.3 and
    # libblas.so.3, and no public header calls LAPACKE or includes <lapacke.h>,
    # so a consumer needs neither the headers nor the -dev package.
    target_link_libraries(${_batchlas_backends_lib}
        PRIVATE
        ${BATCHLAS_NETLIB_LINK_LIBRARIES}
    )
endif()

# Everything below needs the CUDA VENDOR component, which only exists when at
# least one CUDA math library was found.
if(TARGET batchlas_backends_cuda_obj)
    # PRIVATE: PUBLIC exported CUDA::cudart/cublas/cusolver/cusparse into the
    # package interface, which forced find_dependency(CUDAToolkit REQUIRED) on
    # every consumer - including CPU-only teammates who cannot resolve it.
    # libbatchlas_backends_cuda.so already records DT_NEEDED on libcudart.so.13
    # et al, and no public header includes a CUDA header.
    target_link_libraries(${_batchlas_backends_cuda_lib} PRIVATE ${BATCHLAS_CUDA_LINK_LIBRARIES})
endif()

if(BATCHLAS_ACPP_SLM_OPTIN)
    # Every component DT_NEEDs it (via batchlas_dep_options), so it precedes libcuda.so.1 in
    # the global lookup scope that acpp's dlopen'ed CUDA backend resolves cuLaunchKernel in.
    find_package(CUDAToolkit REQUIRED)
    add_library(batchlas_acpp_slm_optin SHARED sycl/acpp_slm_optin.cc)
    target_link_libraries(batchlas_acpp_slm_optin PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    set_target_properties(batchlas_acpp_slm_optin PROPERTIES
        VERSION "${PROJECT_VERSION}" SOVERSION "${PROJECT_VERSION_MAJOR}")
    target_link_libraries(batchlas_dep_options INTERFACE batchlas_acpp_slm_optin)
    install(TARGETS batchlas_acpp_slm_optin LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()

if(BATCHLAS_HAS_ROCM_BACKEND)
    # PRIVATE for the same reason as the netlib and CUDA links above: these are
    # absolute paths under ${ROCM_PATH} and must not ride out on the export.
    target_link_libraries(${_batchlas_backends_rocm_lib} PRIVATE ${BATCHLAS_ROCM_LINK_LIBRARIES})
endif()

# In monolithic mode `batchlas` is the SHARED library itself, already fully
# configured above. In split mode it is the INTERFACE facade over the 16
# components, and it is the facade that carries the --no-as-needed mitigation.
if(NOT BATCHLAS_MONOLITHIC_LIBRARY)
    add_library(batchlas INTERFACE)
    target_include_directories(batchlas
        INTERFACE
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
            # Must stay in lockstep with batchlas_configure_component() above and
            # with INCLUDES DESTINATION in cmake/BatchLASPackaging.cmake.
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_features(batchlas INTERFACE cxx_std_20)
    target_link_libraries(batchlas
        INTERFACE
            batchlas_sycl_options
            ${BATCHLAS_COMPONENT_TARGETS}
    )

    # The component .so files reference each other's symbols but record no
    # DT_NEEDED on one another: their symbol graph has 56 elementary cycles in
    # one 9-node strongly connected component (backends, backends_cuda,
    # extensions_{cta,eigen,factorization,stedc,sytrd,tridiag}, extra -- measured
    # by intersecting each .so's undefined symbols with every sibling's defined
    # ones; the "14 cycles" this comment used to claim was an undercount).
    # CMake refuses to express that (cyclic dependencies are only allowed among
    # static libraries). A toolchain defaulting to -Wl,--as-needed therefore
    # drops libraries the link genuinely needs, and the documented
    # `target_link_libraries(app PRIVATE BatchLAS::batchlas)` recipe fails with
    # an undefined reference to a symbol defined in a sibling component.
    # It keeps every component on the link line; linker options precede link
    # libraries in CMake's link rule, so it covers all of them.
    #
    # BATCHLAS_MONOLITHIC_LIBRARY=ON is what retires this: one .so has no
    # sibling edges at all, so there is nothing for --as-needed to drop and the
    # workaround is deliberately absent from that arm.
    if(UNIX AND NOT APPLE)
        target_link_options(batchlas INTERFACE "-Wl,--no-as-needed")
    endif()
endif()

# The build presets name this target. In monolithic mode the one library IS
# every component, so the name keeps meaning the same thing.
if(BATCHLAS_MONOLITHIC_LIBRARY)
    add_custom_target(batchlas_components DEPENDS batchlas)
else()
    add_custom_target(batchlas_components DEPENDS ${BATCHLAS_COMPONENT_TARGETS})
endif()

# Create namespaced alias
add_library(BatchLAS::batchlas ALIAS batchlas)
