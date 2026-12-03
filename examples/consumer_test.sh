#!/usr/bin/env bash
#
# Install BatchLAS to a throwaway prefix and consume it the way an outside
# project would: a standalone CMake project, find_package(BatchLAS CONFIG
# REQUIRED), build, run, check the numbers.
#
# Nothing here looks at the BatchLAS source or build tree except to install
# from it. Everything the example needs has to come out of the install prefix,
# which is the only way a packaging regression gets caught before a user hits
# it. Run it by hand exactly as CTest does:
#
#   examples/consumer_test.sh --build-dir build --compiler /opt/dpcpp-cuda/bin/clang++
#
# Exit codes: 0 pass, 1 fail, 77 skip (CTest SKIP_RETURN_CODE).

set -uo pipefail

SKIP=77

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

build_dir=""
example_dir="${script_dir}/consumer"
compiler="${BATCHLAS_CONSUMER_CXX_COMPILER:-${CXX:-}}"
cmake_bin="${CMAKE_COMMAND:-cmake}"
work_dir=""
keep=0

usage() {
    sed -n '2,16p' "${BASH_SOURCE[0]}"
    echo
    echo "options: --build-dir DIR --example-dir DIR --compiler PATH --cmake PATH --work-dir DIR --keep"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)   build_dir="$2"; shift 2 ;;
        --example-dir) example_dir="$2"; shift 2 ;;
        --compiler)    compiler="$2"; shift 2 ;;
        --cmake)       cmake_bin="$2"; shift 2 ;;
        --work-dir)    work_dir="$2"; shift 2 ;;
        --keep)        keep=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "consumer_test: unknown argument '$1'" >&2; usage >&2; exit 1 ;;
    esac
done

say()  { printf '[consumer] %s\n' "$*"; }
# On failure the logs are the whole story, so stop the cleanup trap from taking
# them with it.
fail() { keep=1; printf '[consumer] FAIL: %s\n' "$*" >&2; exit 1; }
skip() { printf '[consumer] SKIP: %s\n' "$*"; exit "${SKIP}"; }

# ---------------------------------------------------------------------------
# Phase 0: prerequisites. Missing tools or an unbuilt tree mean this test has
# nothing to say, so skip; only an actual packaging defect may fail it.
# ---------------------------------------------------------------------------
command -v "${cmake_bin}" >/dev/null 2>&1 || skip "cmake not found (${cmake_bin})"
[[ -n "${build_dir}" ]] || skip "no --build-dir given"
[[ -f "${build_dir}/cmake_install.cmake" ]] || skip "no configured BatchLAS build tree at ${build_dir}"
[[ -f "${example_dir}/CMakeLists.txt" ]] || fail "no consumer example at ${example_dir}"

if [[ -z "${compiler}" ]]; then
    skip "no SYCL compiler given (--compiler / BATCHLAS_CONSUMER_CXX_COMPILER / CXX)"
fi
[[ -x "${compiler}" ]] || skip "compiler ${compiler} is not executable"

# The install step copies build products; if nothing was built, that is a
# missing prerequisite rather than a packaging bug.
if ! compgen -G "${build_dir}/src/libbatchlas*.so" >/dev/null && \
   ! compgen -G "${build_dir}/src/libbatchlas*.dylib" >/dev/null && \
   ! compgen -G "${build_dir}/src/libbatchlas*.a" >/dev/null; then
    skip "BatchLAS is not built in ${build_dir} (run the build first)"
fi

if [[ -z "${work_dir}" ]]; then
    work_dir="$(mktemp -d "${TMPDIR:-/tmp}/batchlas-consumer.XXXXXX")" || fail "mktemp failed"
    created_work_dir=1
else
    mkdir -p "${work_dir}" || fail "cannot create ${work_dir}"
    created_work_dir=0
fi
cleanup() {
    if [[ ${keep} -eq 0 && ${created_work_dir} -eq 1 ]]; then
        rm -rf "${work_dir}"
    else
        say "artifacts kept in ${work_dir}"
    fi
}
trap cleanup EXIT

prefix="${work_dir}/prefix"
log_dir="${work_dir}/logs"
mkdir -p "${prefix}" "${log_dir}"

# The SYCL runtime (DPC++ libsycl, AdaptiveCpp libacpp-rt) lives in <compiler>/../lib and
# is not on any RUNPATH: the installed libraries record DT_NEEDED on it and nothing finds it.
compiler_bin_dir="$(cd "$(dirname "${compiler}")" && pwd)"
sycl_lib_dir="$(cd "${compiler_bin_dir}/.." && pwd)/lib"

say "build tree : ${build_dir}"
say "compiler   : ${compiler}"
say "prefix     : ${prefix}"

# ---------------------------------------------------------------------------
# Phase 1: install to the throwaway prefix.
# ---------------------------------------------------------------------------
if ! "${cmake_bin}" --install "${build_dir}" --prefix "${prefix}" >"${log_dir}/install.log" 2>&1; then
    tail -n 40 "${log_dir}/install.log" >&2
    fail "cmake --install failed (full log: ${log_dir}/install.log)"
fi
say "installed ($(find "${prefix}" -type f | wc -l) files)"

# ---------------------------------------------------------------------------
# Phase 2: the package must be findable, and must not squat the consumer's
# include root. Generic top-level directories in <prefix>/include collide with
# every other package under a shared prefix such as /usr/local, and shadow the
# consumer's own headers of the same name. Everything belongs under
# <prefix>/include/batchlas.
# ---------------------------------------------------------------------------
[[ -f "${prefix}/lib/cmake/BatchLAS/BatchLASConfig.cmake" ]] \
    || fail "no BatchLASConfig.cmake under ${prefix}/lib/cmake/BatchLAS"

squatters=()
for d in blas util internal; do
    [[ -e "${prefix}/include/${d}" ]] && squatters+=("include/${d}")
done
if [[ ${#squatters[@]} -gt 0 ]]; then
    fail "install squats the consumer's include root: ${squatters[*]} -- install BatchLAS's headers under \${CMAKE_INSTALL_INCLUDEDIR}/batchlas instead"
fi
say "include root is clean (no top-level blas/, util/, internal/)"

# The matching positive assertion. A clean include root is also what a
# completely broken install(DIRECTORY) destination produces, so check that the
# headers actually landed where <batchlas/...> will find them -- one from each
# moved directory, the generated header, and the umbrella.
for header in batchlas/blas/linalg.hh \
              batchlas/blas/enums.hh \
              batchlas/util/workspace.hh \
              batchlas/internal/ormqr_blocked.hh \
              batchlas/backend_config.h \
              batchlas.hh; do
    [[ -f "${prefix}/include/${header}" ]] \
        || fail "missing installed header: include/${header} -- check install(DIRECTORY)/install(FILES) destinations in cmake/BatchLASPackaging.cmake"
done
# The old export root needed <prefix>/include/batchlas as the include dir, so
# the generated headers were installed to include/batchlas/batchlas/ to be
# spelled <batchlas/...>. With the include ROOT exported that is now one level
# too deep, and nothing in-tree would notice.
[[ -e "${prefix}/include/batchlas/batchlas" ]] \
    && fail "headers are double-nested at include/batchlas/batchlas/ -- the generated-header install(FILES) destination was not updated"
say "public headers are installed under include/batchlas/ and reachable as <batchlas/...>"

# ---------------------------------------------------------------------------
# Phase 3: the actual consumer. Configure, build, run, check the numbers.
# ---------------------------------------------------------------------------
consumer_build="${work_dir}/build-consumer"
configure_consumer() {
    # $1 = build dir, rest = extra cmake args
    local dir="$1"; shift
    "${cmake_bin}" -S "${example_dir}" -B "${dir}" \
        -DCMAKE_CXX_COMPILER="${compiler}" \
        -DCMAKE_PREFIX_PATH="${prefix}" \
        "$@" ${BATCHLAS_CONSUMER_EXTRA_CMAKE_ARGS:-}
}

# A discarded [[nodiscard]] Event is an error here (clang: -Wunused-value, GCC: -Wunused-result):
# the shipped example is what consumers copy, so it must build warning-free on that count.
if ! configure_consumer "${consumer_build}" \
        "-DCMAKE_CXX_FLAGS=-Werror=unused-value -Werror=unused-result" \
        >"${log_dir}/configure.log" 2>&1; then
    tail -n 40 "${log_dir}/configure.log" >&2
    fail "consumer configure failed (full log: ${log_dir}/configure.log)"
fi
if ! "${cmake_bin}" --build "${consumer_build}" --parallel >"${log_dir}/build.log" 2>&1; then
    tail -n 40 "${log_dir}/build.log" >&2
    # If the failure is in the SYCL driver rather than in BatchLAS's headers,
    # -DBATCHLAS_CONSUMER_USE_SYCL_FLAGS=OFF isolates it: the example submits no
    # kernels of its own and compiles without the package's SYCL flags.
    fail "consumer build failed (full log: ${log_dir}/build.log)"
fi
say "consumer configured and built"

# macOS dyld reads DYLD_LIBRARY_PATH, never LD_LIBRARY_PATH.
if [[ "$(uname -s)" == Darwin ]]; then
    export DYLD_LIBRARY_PATH="${sycl_lib_dir}:${prefix}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
else
    export LD_LIBRARY_PATH="${sycl_lib_dir}:${prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
run_log="${log_dir}/run.log"
"${consumer_build}/hello_batched_gemm" >"${run_log}" 2>&1
run_rc=$?
sed 's/^/[consumer]   /' "${run_log}"

if [[ ${run_rc} -eq ${SKIP} ]]; then
    skip "example reported no usable device"
fi
[[ ${run_rc} -eq 0 ]] || fail "consumer example exited ${run_rc}"
grep -q 'PASS' "${run_log}" || fail "consumer example did not report PASS"
say "consumer ran and the numbers are right"

# ---------------------------------------------------------------------------
# Phase 3b: one version everywhere, and find_package draws the major line.
# The installed version.hh, the CMake package (BatchLAS_VERSION), the string the
# consumer compiled in and the SONAME must agree. Then the probes that pin
# SameMajorVersion against a MAJOR.MINOR.PATCH install:
#   MAJOR.0 accepted (the example's own request): ExactVersion refuses it;
#   (MAJOR-1).99 refused: AnyNewerVersion accepts it;
#   MAJOR.(MINOR+1) and (MAJOR+1).0 refused: every CMake mode refuses both, so
#   they only catch a hand-written version file that accepts too much.
# SameMinorVersion passes all of them while MINOR is 0. The probes are first run
# against CMake's own ExactVersion/AnyNewerVersion files, so a probe that stops
# telling the modes apart turns this red.
# ---------------------------------------------------------------------------
version_hh="${prefix}/include/batchlas/version.hh"
[[ -f "${version_hh}" ]] || fail "missing installed header: include/batchlas/version.hh"
hdr_part() { sed -n "s/^#define BATCHLAS_VERSION_$1 *//p" "${version_hh}" | tr -d '"[:space:]'; }
hdr_major="$(hdr_part MAJOR)"
hdr_version="${hdr_major}.$(hdr_part MINOR).$(hdr_part PATCH)"
[[ "$(hdr_part STRING)" == "${hdr_version}" ]] \
    || fail "version.hh: BATCHLAS_VERSION_STRING '$(hdr_part STRING)' is not MAJOR.MINOR.PATCH '${hdr_version}'"
[[ "${hdr_major}" =~ ^[0-9]+$ ]] || fail "version.hh: BATCHLAS_VERSION_MAJOR '${hdr_major}' is not a number"
pkg_version="$(sed -n 's/^-- BatchLAS package version \([^ ]*\) .*/\1/p' "${log_dir}/configure.log" | head -n 1)"
[[ "${pkg_version}" == "${hdr_version}" ]] \
    || fail "find_package reports BatchLAS ${pkg_version:-<none>}, the installed version.hh says ${hdr_version}"
grep -qx "batchlas version = ${hdr_version}" "${run_log}" \
    || fail "the consumer compiled in a BATCHLAS_VERSION_STRING other than ${hdr_version} (see ${run_log})"
if ! compgen -G "${prefix}/lib*/libbatchlas*.so.${hdr_major}" >/dev/null && \
   ! compgen -G "${prefix}/lib*/libbatchlas*.${hdr_major}.dylib" >/dev/null && \
   ! compgen -G "${prefix}/lib*/libbatchlas*.a" >/dev/null; then
    fail "no installed libbatchlas*.so.${hdr_major} / .${hdr_major}.dylib: the SONAME does not follow the major version"
fi
accept_request="${hdr_major}.0"
grep -qx "BATCHLAS_CONSUMER_REQUIRE_VERSION:STRING=${accept_request}" "${consumer_build}/CMakeCache.txt" \
    || fail "the example's find_package did not ask for ${accept_request} (see ${consumer_build}/CMakeCache.txt)"
refuse_requests=("${hdr_major}.$(( $(hdr_part MINOR) + 1 ))" "$((hdr_major + 1)).0")
[[ ${hdr_major} -gt 0 ]] && refuse_requests+=("$((hdr_major - 1)).99")

# The probe set against CMake's own version files for this version.
mode_script="${work_dir}/version-mode.cmake"
cat >"${mode_script}" <<'EOF'
include(CMakePackageConfigHelpers)
write_basic_package_version_file("${OUT}" VERSION "${VER}" COMPATIBILITY "${MODE}")
set(PACKAGE_FIND_VERSION "${REQ}")
string(REPLACE "." ";" _parts "${REQ}")
list(LENGTH _parts PACKAGE_FIND_VERSION_COUNT)
list(GET _parts 0 PACKAGE_FIND_VERSION_MAJOR)
list(GET _parts 1 PACKAGE_FIND_VERSION_MINOR)
set(PACKAGE_FIND_VERSION_PATCH 0)
include("${OUT}")
message("compatible=${PACKAGE_VERSION_COMPATIBLE}")
EOF
mode_accepts() {
    # $1 = COMPATIBILITY mode, $2 = request; exit 0 iff that mode's file accepts the request
    local out
    out="$("${cmake_bin}" -DMODE="$1" -DREQ="$2" -DVER="${hdr_version}" \
        -DOUT="${work_dir}/version-$1.cmake" -P "${mode_script}" 2>&1)" \
        || fail "cmake -P ${mode_script} (${1}, ${2}) failed: ${out}"
    [[ "${out}" == *"compatible=TRUE"* ]]
}
mode_accepts SameMajorVersion "${accept_request}" \
    || fail "probe self-check: SameMajorVersion refuses ${accept_request}"
any_newer_caught=0
for req in "${refuse_requests[@]}"; do
    ! mode_accepts SameMajorVersion "${req}" || fail "probe self-check: SameMajorVersion accepts ${req}"
    mode_accepts AnyNewerVersion "${req}" && any_newer_caught=1
done
! mode_accepts ExactVersion "${accept_request}" \
    || fail "probe self-check: ExactVersion accepts ${accept_request}, so that probe cannot tell it apart"
[[ ${hdr_major} -eq 0 || ${any_newer_caught} -eq 1 ]] \
    || fail "probe self-check: AnyNewerVersion refuses all of ${refuse_requests[*]}, so no probe tells it apart"

for req in "${refuse_requests[@]}"; do
    req_log="${log_dir}/configure-request-${req}.log"
    if configure_consumer "${work_dir}/build-request-${req}" \
            -DBATCHLAS_CONSUMER_REQUIRE_VERSION="${req}" >"${req_log}" 2>&1; then
        fail "find_package(BatchLAS ${req}) accepted a ${hdr_version} install (full log: ${req_log})"
    fi
    # CMake lists the rejected candidate with its version; anything else failed for another reason.
    grep -q "version: ${hdr_version}" "${req_log}" || {
        tail -n 40 "${req_log}" >&2
        fail "find_package(BatchLAS ${req}) failed, but not by refusing version ${hdr_version} (full log: ${req_log})"
    }
done
say "version ${hdr_version}: version.hh, package, compiled string and SONAME agree;" \
    "find_package accepts ${accept_request}, refuses ${refuse_requests[*]}" \
    "(probes checked against CMake's ExactVersion/AnyNewerVersion files)"

# ---------------------------------------------------------------------------
# Phase 4: the include-collision probe. Build the same example again with
# consumer-owned blas/enums.hh, util/workspace.hh and internal/ormqr_blocked.hh
# ahead of BatchLAS's headers -- see consumer/decoy_include/util/workspace.hh.
#
# Phase 2 proves the install does not squat the include ROOT. This proves the
# other half: that no installed BatchLAS header reaches for an unprefixed
# <blas/...>, <util/...> or <internal/...> spelling, which would find the
# consumer's file instead. Both halves are needed; the include root was already
# clean while every internal spelling was still unprefixed.
#
# This is a hard assertion now. Anything but a clean build is a failure.
# ---------------------------------------------------------------------------
decoy_build="${work_dir}/build-decoy"
decoy_log="${log_dir}/decoy.log"
decoy_rc=0
if configure_consumer "${decoy_build}" -DBATCHLAS_CONSUMER_DECOY=ON >"${decoy_log}" 2>&1; then
    "${cmake_bin}" --build "${decoy_build}" --parallel >>"${decoy_log}" 2>&1
    decoy_rc=$?
else
    decoy_rc=1
fi

if [[ ${decoy_rc} -eq 0 ]]; then
    say "include-collision probe: CLEAN -- consumer headers named blas/enums.hh, util/workspace.hh and"
    say "                         internal/ormqr_blocked.hh shadow nothing; BatchLAS is reachable only as <batchlas/...>"
elif grep -q 'BATCHLAS_DECOY_[A-Z_]*_SHADOWED' "${decoy_log}"; then
    grep -o 'BATCHLAS_DECOY_[A-Z_]*_SHADOWED' "${decoy_log}" | sort -u | sed 's/^/[consumer]   /'
    tail -n 40 "${decoy_log}" >&2
    fail "REGRESSION: an installed BatchLAS header still spells an unprefixed <blas/...>, <util/...> or <internal/...> include (full log: ${decoy_log})"
else
    tail -n 40 "${decoy_log}" >&2
    fail "include-collision probe failed for an unexpected reason (full log: ${decoy_log})"
fi

# ---------------------------------------------------------------------------
# Phase 5: the namespace probe. Build the same example a third time with
# BATCHLAS_GLOBAL_NAMES defined, which switches ON the opt-in compatibility
# shims at the bottom of the util headers.
#
# Phases 2 and 4 prove BatchLAS claims only `batchlas` in the consumer's INCLUDE
# root. This proves the same thing one level down, in the consumer's C++ GLOBAL
# NAMESPACE: by default (Phase 3) Queue, Device, Event, Span, UnifiedVector,
# BumpAllocator, Vendor, Policy, DeviceType and friends do not exist at global
# scope at all, and tests/util_global-names_suite.cc proves a consumer's own
# ::Device compiles next to them.
#
# This phase keeps the opt-in honest: code written against the 1.0 default
# defines BATCHLAS_GLOBAL_NAMES, and the identical main.cc must still build with
# the shims on (the using-declarations must name live batchlas entities).
#
# The static guard on our own side is .github/ci/check_no_global_names.py, which
# needs no build. This is the end-to-end half it cannot do.
# ---------------------------------------------------------------------------
ns_build="${work_dir}/build-nsprobe"
ns_log="${log_dir}/nsprobe.log"
ns_rc=0
if configure_consumer "${ns_build}" \
        -DCMAKE_CXX_FLAGS=-DBATCHLAS_GLOBAL_NAMES >"${ns_log}" 2>&1; then
    "${cmake_bin}" --build "${ns_build}" --parallel >>"${ns_log}" 2>&1
    ns_rc=$?
else
    ns_rc=1
fi

if [[ ${ns_rc} -eq 0 ]]; then
    say "namespace probe: CLEAN -- the example also builds with the opt-in"
    say "                 BATCHLAS_GLOBAL_NAMES shims switched on"
else
    tail -n 40 "${ns_log}" >&2
    fail "REGRESSION: the consumer example no longer builds with BATCHLAS_GLOBAL_NAMES defined; a shim names an entity that is not in namespace batchlas, or collides with another (full log: ${ns_log})"
fi

# The same example without CMake: one compiler line from batchlas.pc, run with the install
# prefix off the loader path, so the .pc's -rpath (not LD_LIBRARY_PATH) finds libbatchlas.
pc_file="$(find "${prefix}" -name batchlas.pc -path '*/pkgconfig/*' | head -n 1)"
[[ -n "${pc_file}" ]] || fail "no batchlas.pc under ${prefix} -- see batchlas_install_pkgconfig in cmake/BatchLASPackaging.cmake"
pkg_config="${PKG_CONFIG:-pkg-config}"
pc_skipped=""
if command -v "${pkg_config}" >/dev/null 2>&1; then
    pc_log="${log_dir}/pkgconfig-build.log"
    pc_run_log="${log_dir}/pkgconfig-run.log"
    pc_exe="${work_dir}/hello_pkgconfig"
    PKG_CONFIG_PATH="$(dirname "${pc_file}")"
    export PKG_CONFIG_PATH
    pc_flags="$("${pkg_config}" --cflags --libs batchlas)" || fail "pkg-config cannot read ${pc_file}"
    # The .pc names no -std (acpp refuses two); the consumer picks C++20 or later.
    echo "${compiler} -std=c++20 ${example_dir}/main.cc ${pc_flags} -o ${pc_exe}" >"${pc_log}"
    # shellcheck disable=SC2086 # pc_flags is a flag list
    "${compiler}" -std=c++20 "${example_dir}/main.cc" ${pc_flags} -o "${pc_exe}" >>"${pc_log}" 2>&1 || {
        tail -n 40 "${pc_log}" >&2
        fail "pkg-config consumer build failed (full log: ${pc_log})"
    }
    # Linux keeps the compiler's lib dir (never the prefix): DPC++ dlopens its UR adapters
    # (libur_adapter_cuda.so) by name, and without it the program finds no device.
    if [[ "$(uname -s)" == Darwin ]]; then
        pc_env=(env -u DYLD_LIBRARY_PATH)
    else
        pc_env=(env LD_LIBRARY_PATH="${sycl_lib_dir}")
    fi
    # The run gets its own log: the build log quotes main.cc, which contains "PASS".
    "${pc_env[@]}" "${pc_exe}" >"${pc_run_log}" 2>&1
    pc_rc=$?
    if [[ ${pc_rc} -eq ${SKIP} ]]; then
        say "pkg-config probe: built; run skipped (no usable device)"
    elif [[ ${pc_rc} -ne 0 ]] || ! grep -q 'PASS' "${pc_run_log}"; then
        tail -n 40 "${pc_run_log}" >&2
        fail "pkg-config consumer exited ${pc_rc} without PASS (full log: ${pc_run_log})"
    else
        say "pkg-config probe: CLEAN -- built from 'pkg-config --cflags --libs batchlas' alone, ran without the prefix on the loader path"
    fi
else
    say "pkg-config probe: SKIPPED (${pkg_config} not found; set PKG_CONFIG to its path)"
    pc_skipped=" (pkg-config probe skipped)"
fi

say "PASS${pc_skipped}"
exit 0
