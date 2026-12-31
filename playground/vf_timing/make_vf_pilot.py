"""Patch a copy of benchmarks/select_pilot_benchmark.cc into vf_pilot.cc: time only what a caller gets
(race settled), print absolute ms, and take fixed shapes. usage: make_vf_pilot.py IN OUT"""
import sys
s = open(sys.argv[1]).read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
sub('class Shapes {', 'std::vector<int> g_fixed;  // consumed in call order\nstd::size_t g_at = 0;\nbool fixed_next(int& v) { if (g_at >= g_fixed.size()) return false; v = g_fixed[g_at++]; return true; }\n\nclass Shapes {')
sub('    int log_uniform(int lo, int hi) {\n', '    int log_uniform(int lo, int hi) {\n        if (int v; fixed_next(v)) return v;\n')
sub('    bool coin() { return', '    bool coin() { if (int v; fixed_next(v)) return v != 0; return')
# spmm: a fixed transA flag as the 4th number
sub('    const Transpose nt = Transpose::NoTrans;\n    return {"spmm", "n="', '    const Transpose nt = Transpose::NoTrans;\n    const Transpose tA = !g_fixed.empty() && s.coin() ? (std::is_same_v<Scalar, float> ? Transpose::Trans : Transpose::ConjTrans) : nt;\n    return {"spmm", std::string(tA == nt ? "N" : "T") + " n="')
i = s.index('Problem spmm_problem'); t = s[i:]
assert t.count('Scalar(0), nt, nt') == 2
s = s[:i] + t.replace('Scalar(0), nt, nt', 'Scalar(0), tA, nt')
a = s.index('// Seconds per mode over the best arm'); b = s.index('template <typename Scalar>\nvoid run(Queue& q')
s = s[:a] + '''void measure(const Problem& p, std::string_view dtype, std::vector<Score>&) {
    try {
        ScopedEnvVar mode("BATCHLAS_SELECT", "race");
        std::size_t before = 0;
        int calls = 0;
        const auto start = std::chrono::steady_clock::now();
        do {
            before = select::race::raced_calls();
            (void)p.call();
            ++calls;
        } while ((select::race::raced_calls() > before || calls < 5) && calls < 5000 &&
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 6.0);
        std::vector<double> t;
        double sum = 0;
        while (t.size() < 9 || (sum < 0.02 && t.size() < 200)) { t.push_back(p.call()); sum += t.back(); }
        std::printf("T,%s,%s,%s,%.5f,%d\\n", p.op.c_str(), std::string(dtype).c_str(), p.shape.c_str(), median(t) * 1e3, calls);
    } catch (const std::exception& e) {
        std::printf("X,%s,%s,%s,%s\\n", p.op.c_str(), std::string(dtype).c_str(), p.shape.c_str(), e.what());
    }
    std::fflush(stdout);
}

''' + s[b:]
sub('        for (std::size_t m = 0; scores[0].count > 0', '        for (std::size_t m = 0; false && scores[0].count > 0')
sub('    run<float>(q, ops, shapes, seed);\n    run<std::complex<float>>(q, ops, shapes, seed);\n', '''    // Known weak spots: op, numbers in the order the problem asks for them.
    const std::vector<std::pair<std::string, std::vector<int>>> weak{
        {"geqrf", {4, 4, 16384}}, {"geqrf", {8, 8, 16384}}, {"geqrf", {9, 9, 16384}}, {"geqrf", {16, 8, 16384}},
        {"geqrf", {32, 32, 4096}}, {"getri", {2, 1, 16384}}, {"getri", {8, 1, 16384}}, {"getri", {32, 1, 4096}},
        {"getrf", {4, 1, 16384}}, {"getrf", {17, 1, 16384}}, {"getrf", {48, 1, 2048}}, {"getrs", {4, 4, 16384}},
        {"getrs", {30, 88, 593}}, {"potrf", {96, 1, 2048}}, {"potrf", {128, 1, 512}}, {"trsm", {1, 1, 16384, 1, 1}},
        {"trsm", {16, 16, 4096, 1, 1}}, {"trsm", {64, 64, 1024, 0, 1}}, {"syev", {48, 128, 1}}, {"syev", {64, 128, 1}},
        {"syev", {105, 256, 1}}, {"syev", {512, 32, 1}}, {"gemm", {32, 32, 96, 1024, 1, 1}},
        {"gemm", {876, 37, 318, 415, 1, 1}}, {"syrk", {128, 4096, 1}}, {"syr2k", {128, 4096, 1}},
        {"trmm", {64, 1, 1}}, {"spmm", {16, 16, 1, 1}}, {"spmm", {256, 16, 8, 1}}, {"gemv", {64, 1024, 1}},
        {"gemm", {512, 512, 512, 1, 1, 1}}, {"potrf", {512, 1, 1}}};
    for (const auto& [op, v] : weak) {
        if (ops != "all" && ("," + ops + ",").find("," + op + ",") == std::string::npos) continue;
        g_fixed = v; g_at = 0; std::printf("# weak\\n"); run<float>(q, op, 1, seed);
        g_fixed = v; g_at = 0; run<std::complex<float>>(q, op, 1, seed);
    }
    g_fixed.clear(); g_at = 0;
    std::printf("# random\\n");
    run<float>(q, ops, shapes, seed);
    run<std::complex<float>>(q, ops, shapes, seed);
''')
open(sys.argv[2], 'w').write(s)
