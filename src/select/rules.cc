// SPDX-License-Identifier: MIT
// Every op's rule list, fitted to recorded timings with equal weight per device (her2k and sygvd had
// none: to a hand ranking). Two gemm kernels (reg:m=128, splitk:m=128) come from RTX 4090
// timings. evidence: docs/design/rules-and-race.md#rules-and-race-the-rules

#include <src/select/race.hh>

#include <array>

namespace batchlas::select::race {
namespace {

constexpr std::array gemm{
    Rule{"m<=12", "direct small wide:m=64:n=64:k=8 tiled wide:m=16:n=16:k=16"},
    Rule{"tb=C n<=32", "wide:m=16:n=16:k=16 wide:m=64:n=32:k=16 small wide:m=32:n=32:k=16"},
    Rule{"ta=C n<=48 k>8", "wide:m=16:n=16:k=16 wide:m=32:n=32:k=16 wide:m=64:n=64:k=16 small"},
    Rule{"n>512 m<=32 batch>96",
         "wide:m=32:n=64:k=16 wide:m=16:n=16:k=16 wide:m=32:n=128:k=16 wide:m=32:n=32:k=16 "
         "reg:m=128:n=128:k=8:u=1"},
    Rule{"m>512 batch<=96 k>12",
         "wide:m=16:n=16:k=16 wide:m=64:n=64:k=8 splitk:m=16:n=16:k=16:s=2 reg:m=64:n=64:k=16:u=1"},
    Rule{"k>256 m>32 n<=128", "splitk:m=64:n=32:k=16:s=2 splitk:m=16:n=16:k=16:s=4 vendor "
                              "splitk:m=64:n=32:k=16:s=4 wide:m=64:n=64:k=16"},
    Rule{"k>256 batch>1024", "splitk:m=128:n=32:k=16:s=4"},
    Rule{"m<=32", "wide:m=16:n=16:k=16 wide:m=32:n=32:k=16 small wide:m=64:n=64:k=8 wide:m=32:n=64:k=16"},
    Rule{"", "wide:m=64:n=64:k=8 wide:m=16:n=16:k=16 wide:m=32:n=32:k=16 vendor reg:m=128:n=128:k=8:u=1 "
             "wide:m=64:n=64:k=16 "
             "wide:m=64:n=32:k=16 direct"},
};

constexpr std::array trsm{
    Rule{"batch<=8 q>128 trans!=T", "blocked cta sg_left"},
    Rule{"order>192 bytes<=4 q<=48", "vendor blocked"},
    Rule{"batch<=96 q>12", "cta blocked sg_left"},
    Rule{"order<=4 side=L", "sg_left cta vendor blocked"},
    Rule{"", "blocked sg_left vendor cta"},
};

constexpr std::array syev{
    Rule{"n<=2 batch>16 jobz=V", "jacobi cta_fused vendor"},
    Rule{"n>1024 jobz=N batch>16", "two_stage vendor"},
    Rule{"n>128 bytes>8 batch<=128", "vendor"},
    Rule{"n>16 n<=24 jobz=V", "cta cta_fused vendor"},
    Rule{"n<=4 real", "jacobi cta_fused"},
    Rule{"n<=16", "cta_fused jacobi vendor cta"},
    Rule{"", "blocked cta_fused vendor cta jacobi two_stage"},
};

constexpr std::array geev{
    Rule{"", "wg vendor"},  // one kernel on a GPU: nothing to race
};

constexpr std::array gemv{
    Rule{"out<=4 red>48 batch<=1024", "cta direct"},
    Rule{"red<=16 out>1", "direct cta vendor"},
    Rule{"trans=N out<=2", "direct vendor"},
    Rule{"red>96 trans=N", "vendor direct"},
    Rule{"batch<=32", "cta direct vendor"},
    Rule{"red<=96 batch<=4096 out<=384", "direct cta vendor"},
    Rule{"red>48 out>8", "vendor cta direct"},
    Rule{"red>64", "cta vendor direct"},
    Rule{"", "direct cta vendor"},
};

constexpr std::array geqrf{
    Rule{"bytes<=4 n<=8 aspect<=1", "blocked tiny"},
    Rule{"n<=16 aspect<=16", "vendor tiny cta"},
    Rule{"bytes<=4 form=tall n>4", "blocked vendor cta"},
    Rule{"n>24 form=tall aspect>4", "blocked cta vendor"},
    Rule{"n>96", "blocked cta"},
    Rule{"n>24 aspect<=2 n>48", "cta vendor blocked"},
    Rule{"n<=64", "vendor tiny cta"},
    Rule{"", "blocked vendor cta tiny"},
};

constexpr std::array gesv{
    Rule{"n<=16 nrhs<=1", "tiny blocked"},
    Rule{"bytes>4 real n>8", "blocked tiny"},
    Rule{"", "tiny blocked"},
};

constexpr std::array gesvd{
    Rule{"n>16 m<=1", "blocked cta vendor jacobi"},
    Rule{"m>16 n<=1", "blocked cta vendor jacobi"},
    Rule{"herm!=N vec=all m>8", "cta"},
    Rule{"m>32", "blocked jacobi"},
    Rule{"n>16 m<=4", "blocked cta jacobi vendor"},
    Rule{"herm!=N m<=16 m>1", "cta blocked"},
    Rule{"m>16 n<=8", "blocked jacobi cta vendor"},
    Rule{"n>32", "blocked jacobi"},
    Rule{"", "jacobi blocked cta vendor"},
};

constexpr std::array getrf{
    Rule{"n<=1 bytes<=4 batch<=384", "cta tiny blocked"},
    Rule{"n>32 n<=96 bytes>4", "vendor blocked cta"},
    Rule{"n<=16 n>12 complex", "cta tiny"},
    Rule{"n>16 n<=24 bytes>4", "cta tiny blocked vendor"},
    Rule{"n<=16", "tiny cta vendor"},
    Rule{"", "blocked tiny cta vendor"},
};

constexpr std::array getri{
    Rule{"complex bytes<=8 n>56 n<=110 batch>192", "vendor fused blocked"},
    Rule{"bytes<=4 n>77 n<=100 batch>192 batch<=2048", "blocked fused vendor"},
    Rule{"", "fused blocked vendor"},
};

constexpr std::array getrs{
    Rule{"nrhs>256 n>2", "blocked vendor"},
    Rule{"bytes>8 batch<=2 nrhs>4", "vendor cta"},
    Rule{"nrhs>8 nrhs<=12 n>16", "vendor blocked"},
    Rule{"batch>4096 real n<=32", "blocked vendor cta"},
    Rule{"", "cta blocked vendor"},
};

constexpr std::array hemm{
    Rule{"m>512", "mirror"},
    Rule{"n>512", "expand mirror"},
    Rule{"", "mirror expand vendor"},
};

constexpr std::array her2k{
    Rule{"n<=64 batch<=1", "vendor"},
    Rule{"n>192 k<=64", "triangular fold"},
    Rule{"", "fold triangular vendor"},
};

constexpr std::array herk{
    Rule{"n<=24 batch>2048", "fold gram"},
    Rule{"", "gram triangular fold vendor"},
};

constexpr std::array orgqr{
    Rule{"complex n>256 m>1024", "vendor"},
    Rule{"batch<=4", "blocked vendor"},
    Rule{"", "blocked"},
};

constexpr std::array ormqr{
    Rule{"", "blocked vendor"},
};

constexpr std::array posv{
    Rule{"n>128 batch<=256", "cta blocked"},
    Rule{"batch<=8 n>2", "cta tiny"},
    Rule{"n<=4", "tiny blocked cta"},
    Rule{"n>32 nrhs<=4", "cta blocked"},
    Rule{"", "blocked cta tiny"},
};

constexpr std::array potrf{
    Rule{"complex batch>4096", "tiny lpanel:panel=8 cta vendor"},
    Rule{"n>64 batch<=16384", "vendor lpanel:panel=8 blocked lpanel:panel=16"},
    Rule{"n>32 bytes<=4", "cta lpanel:panel=8 blocked lpanel:panel=16"},
    Rule{"n>32 batch<=16384", "vendor cta lpanel:panel=8 blocked lpanel:panel=16"},
    Rule{"bytes<=4", "tiny lpanel:panel=8 blocked vendor cta lpanel:panel=16"},
    Rule{"n>16 batch>128", "lpanel:panel=8 cta vendor tiny blocked"},
    Rule{"", "tiny vendor lpanel:panel=8 cta blocked lpanel:panel=16"},
};

constexpr std::array potri{
    Rule{"n>192", "blocked:nb=128 blocked:nb=64"},
    Rule{"", "cta blocked:nb=64 blocked:nb=128 blocked:nb=32 vendor"},
};

constexpr std::array potrs{
    Rule{"n<=2", "fused trsm"},
    Rule{"bytes>4 n<=16 batch>512", "trsm fused"},
    Rule{"", "fused trsm"},
};

// On a CPU queue, fitted to an M5 Max and a Xeon: starting `direct` costs up to 0.11 ms, but the vendor call takes
// one matrix at a time, and a threaded BLAS can stall for 3 ms on each complex matrix of 4096 elements or more.
// Machines differ, so these only lead: a CPU queue races gemv too.
constexpr std::array gemv_cpu{
    Rule{"batch<=1", "vendor", true},  // the BLAS has threads of its own here
    Rule{"batch<=32 out*red*batch<=20000", "vendor", true},  // mostly tens of us at most: little to win
    Rule{"real batch<=256 out*red*batch<=200000", "vendor direct"},
    Rule{"complex batch<=256 out*red*batch<=200000 out*red<=4095", "vendor direct"},
    Rule{"", "direct vendor"},
};

// On a CPU queue, from 40 shapes on an M5 Max: LAPACK takes 0.3 of the native kernels' time on average, but `cta` is up to
// 1.7x faster on many tiny matrices, and elsewhere on cfloat up to order 78 (an older OpenBLAS). Starting it costs 0.1 ms or more.
constexpr std::array potri_cpu{
    Rule{"n*n*n*batch<=100000", "vendor", true},
    Rule{"real n>32", "vendor", true},
    Rule{"n>128", "vendor", true},
    Rule{"", "vendor cta"},
};

// Not raced: each kernel moves the CSR arrays between host and GPU, so a run changes the other's next time.
constexpr std::array spmm{
    Rule{"m<=1 batch>4", "direct vendor"},
    Rule{"batch<=8 transA!=N m<=192", "vendor direct"},
    Rule{"", "direct vendor"},
};

// On a CPU queue. A ranking by hand, never timed.
constexpr std::array spmm_cpu{
    Rule{"transA=N transB=T complex bytes<=8", "vendor direct"},
    Rule{"transA=N", "direct vendor"},
    Rule{"", "vendor direct"},
};

// On a CPU queue. LAPACK's ?sygst calls a small BLAS routine per column, so two trsm beat it up to order 100 to 250.
constexpr std::array sygst_cpu{
    Rule{"n<=2", "vendor", true},
    Rule{"n>256", "vendor", true},
    Rule{"", "twosided vendor"},
};

constexpr std::array sygst{
    Rule{"n<=8 uplo=L n>2", "blocked:nb=32 blocked:nb=256 twosided blocked:nb=128"},
    Rule{"bytes<=4 n>32 n<=256", "twosided blocked:nb=64 blocked:nb=128"},
    Rule{"complex batch>4096", "blocked:nb=64 twosided blocked:nb=32"},
    Rule{"n>384", "blocked:nb=256 twosided blocked:nb=128 blocked:nb=64"},
    Rule{"batch>4096 n>32 bytes<=4", "twosided blocked:nb=32 blocked:nb=64"},
    Rule{"n<=32", "blocked:nb=64 blocked:nb=256 blocked:nb=32 twosided blocked:nb=128"},
    Rule{"n<=256 n>32 batch<=384", "twosided blocked:nb=128 blocked:nb=64"},
    Rule{"", "blocked:nb=128 twosided blocked:nb=64 blocked:nb=256 blocked:nb=32 vendor"},
};

constexpr std::array sygvd{
    Rule{"batch<=4", "compose vendor"},
    Rule{"", "compose"},
};

constexpr std::array symm{
    Rule{"batch>1024", "expand mirror"},
    Rule{"batch<=2 m<=192", "vendor expand"},
    Rule{"bytes>4", "expand vendor"},
    Rule{"m<=128 batch<=1024", "mirror expand vendor"},
    Rule{"form!=tall batch>2", "expand mirror"},
    Rule{"n>4", "mirror vendor expand"},
    Rule{"", "expand mirror vendor"},
};

constexpr std::array syr2k{
    Rule{"n>1024 batch>1", "triangular vendor"},
    Rule{"k>1024 n<=512", "vendor"},
    Rule{"batch<=2 k>48", "vendor triangular"},
    Rule{"", "triangular vendor"},
};

constexpr std::array syrk{
    Rule{"bytes<=4 k<=512 n<=64", "gram triangular vendor"},
    Rule{"batch<=2", "vendor triangular gram"},
    Rule{"n<=64 k<=512", "gram vendor triangular"},
    Rule{"batch<=4 n>8", "vendor triangular gram"},
    Rule{"", "gram triangular vendor"},
};

constexpr std::array sysv{
    Rule{"n>16 batch>1024 nrhs>1", "compose cta"},
    Rule{"batch>8192 bytes<=4 nrhs>1", "compose cta"},
    Rule{"batch>4096 nrhs>4", "compose cta"},
    Rule{"nrhs<=16", "cta compose"},
    Rule{"", "compose cta"},
};

constexpr std::array sytrf{
    Rule{"n<=64 batch<=1024", "wg blocked"},
    Rule{"bytes<=4 batch>32", "cta blocked wg"},
    Rule{"n<=64", "wg cta blocked"},
    Rule{"batch<=4", "blocked wg cta vendor"},
    Rule{"", "blocked wg cta"},
};

constexpr std::array sytrs{
    Rule{"batch<=32 nrhs<=16", "wg"},
    Rule{"nrhs>64 batch>128", "blocked cta"},
    Rule{"n<=64", "cta wg blocked"},
    Rule{"nrhs<=4", "wg cta blocked"},
    Rule{"", "blocked wg cta vendor"},
};

constexpr std::array trmm{
    Rule{"batch<=4 complex", "vendor expand"},
    Rule{"batch<=8 q<=1 order>128", "expand vendor"},
    Rule{"batch<=96 batch>1", "triangular expand"},
    Rule{"batch<=1", "vendor triangular expand"},
    Rule{"q>96 batch>1", "triangular expand vendor"},
    Rule{"", "expand triangular vendor"},
};

constexpr std::array sets{
    RuleSet{"gemm", "m:1 n:1 k:1 batch:1", 8, gemm},
    RuleSet{"trsm", "order:2 q:1 batch:1", 4, trsm},
    RuleSet{"syev", "n:3 batch:1", 4, syev},
    RuleSet{"geev", "n:3 batch:1", 4, geev},
    RuleSet{"gemv", "out:1 red:1 batch:1", 4, gemv},
    RuleSet{"geqrf", "n:3 aspect:1 batch:1", 4, geqrf},
    RuleSet{"gesv", "n:3 nrhs:1 batch:1", 4, gesv},
    RuleSet{"gesvd", "m:1.5 n:1.5 batch:1", 4, gesvd},
    RuleSet{"getrf", "n:3 batch:1", 4, getrf},
    RuleSet{"getri", "n:3 batch:1", 4, getri},
    RuleSet{"getrs", "n:2 nrhs:1 batch:1", 4, getrs},
    RuleSet{"hemm", "m:1 n:1 batch:1", 4, hemm},
    RuleSet{"her2k", "n:2 k:1 batch:1", 4, her2k},
    RuleSet{"herk", "n:2 k:1 batch:1", 4, herk},
    RuleSet{"orgqr", "m:1 n:2 batch:1", 4, orgqr},
    RuleSet{"ormqr", "m:1 k:1 q:1 batch:1", 4, ormqr},
    RuleSet{"posv", "n:3 nrhs:1 batch:1", 4, posv},
    RuleSet{"potrf", "n:3 batch:1", 4, potrf},
    RuleSet{"potri", "n:3 batch:1", 4, potri},
    RuleSet{"potrs", "n:2 nrhs:1 batch:1", 4, potrs},
    RuleSet{"spmm", "m:1 nrhs:1 batch:1", 1, spmm},
    RuleSet{"sygst", "n:3 batch:1", 4, sygst},
    RuleSet{"sygvd", "n:3 batch:1", 4, sygvd},
    RuleSet{"symm", "m:1 n:1 batch:1", 4, symm},
    RuleSet{"syr2k", "n:2 k:1 batch:1", 4, syr2k},
    RuleSet{"syrk", "n:2 k:1 batch:1", 4, syrk},
    RuleSet{"sysv", "n:3 nrhs:1 batch:1", 4, sysv},
    RuleSet{"sytrf", "n:3 batch:1", 4, sytrf},
    RuleSet{"sytrs", "n:2 nrhs:1 batch:1", 4, sytrs},
    RuleSet{"trmm", "order:2 q:1 batch:1", 4, trmm},
};

}  // namespace

const RuleSet* rules_of(std::string_view op, bool gpu) {
    static constexpr std::array cpu{RuleSet{"gemv", "out:1 red:1 batch:1", 4, gemv_cpu, true},
                                    RuleSet{"potri", "n:3 batch:1", 2, potri_cpu, true},
                                    RuleSet{"spmm", "m:1 nrhs:1 batch:1", 1, spmm_cpu},
                                    RuleSet{"sygst", "n:3 batch:1", 2, sygst_cpu, true}};
    for (const RuleSet& s : gpu ? std::span<const RuleSet>(sets) : cpu)
        if (s.op == op) return &s;
    return nullptr;
}

}  // namespace batchlas::select::race
