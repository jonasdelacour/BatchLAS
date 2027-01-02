set(UTIL_SOURCES
    queue-impl.cc
    # The only translation unit in the library that calls std::getenv. Its home
    # is here rather than in src/core because <batchlas/util/env.hh> -- the read
    # side it shares a contract with -- is a util header, and because the Queue
    # constructor that latches configure() shut lives next door in queue-impl.cc.
    settings.cc
    sycl-util-impl.cc
)

target_sources(batchlas_util_obj PRIVATE ${UTIL_SOURCES})

# Matrix utilities (norm, cond, transpose, ...): their own component library, batchlas_extra.
set(EXTRA_SOURCES
    norm.cc
    lange_norm.cc
    cond.cc
    random_cond.cc
    transpose.cc
    elementwise.cc
    slogdet.cc
    lstsq.cc
    solve_banded.cc
    matrix_checks.cc
)

target_sources(batchlas_extra_obj PRIVATE ${EXTRA_SOURCES})
