// SPDX-License-Identifier: MIT
// The rule lists of the pilot ops, fitted to the timed rows of the sm_120 and apple_m5_max tables
// with equal weight per device. Two gemm kernels (reg:m=128, splitk:m=128) were added from RTX 4090 timings. evidence: docs/design/rules-and-race.md#rules-and-race-the-rules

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

constexpr std::array sets{
    RuleSet{"gemm", "m:1 n:1 k:1 batch:1", 8, gemm},
    RuleSet{"trsm", "order:2 q:1 batch:1", 4, trsm},
    RuleSet{"syev", "n:3 batch:1", 4, syev},
};

}  // namespace

const RuleSet* rules_of(std::string_view op) {
    for (const RuleSet& s : sets)
        if (s.op == op) return &s;
    return nullptr;
}

}  // namespace batchlas::select::race
