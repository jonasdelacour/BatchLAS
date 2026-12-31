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
sub('    run<float>(q, ops, shapes, seed);\n    run<std::complex<float>>(q, ops, shapes, seed);\n', '''    // Prime and composite sizes; known weak spots: op, numbers in the order the problem asks for them.
    const std::vector<std::pair<std::string, std::vector<int>>> weak{
        {"syev", {47, 128, 1}},
        {"syev", {47, 1024, 1}},
        {"syev", {48, 128, 1}},
        {"syev", {48, 1024, 1}},
        {"syev", {49, 128, 1}},
        {"syev", {49, 1024, 1}},
        {"syev", {63, 128, 1}},
        {"syev", {63, 1024, 1}},
        {"syev", {64, 128, 1}},
        {"syev", {64, 1024, 1}},
        {"syev", {73, 128, 1}},
        {"syev", {73, 1024, 1}},
        {"syev", {79, 128, 1}},
        {"syev", {79, 1024, 1}},
        {"syev", {96, 128, 1}},
        {"syev", {96, 1024, 1}},
        {"syev", {97, 128, 1}},
        {"syev", {97, 1024, 1}},
        {"syev", {101, 128, 1}},
        {"syev", {101, 1024, 1}},
        {"syev", {105, 128, 1}},
        {"syev", {105, 1024, 1}},
        {"syev", {127, 128, 1}},
        {"syev", {127, 1024, 1}},
        {"syev", {128, 128, 1}},
        {"syev", {128, 1024, 1}},
        {"getri", {31, 1, 1024}},
        {"getri", {31, 1, 128}},
        {"getri", {32, 1, 1024}},
        {"getri", {32, 1, 128}},
        {"getri", {47, 1, 1024}},
        {"getri", {47, 1, 128}},
        {"getri", {48, 1, 1024}},
        {"getri", {48, 1, 128}},
        {"getri", {73, 1, 1024}},
        {"getri", {73, 1, 128}},
        {"getri", {96, 1, 1024}},
        {"getri", {96, 1, 128}},
        {"getri", {97, 1, 1024}},
        {"getri", {97, 1, 128}},
        {"getri", {127, 1, 1024}},
        {"getri", {127, 1, 128}},
        {"getrs", {48, 1, 1024}},
        {"getrs", {48, 16, 1024}},
        {"getrs", {48, 17, 1024}},
        {"getrs", {48, 31, 1024}},
        {"getrs", {48, 64, 1024}},
        {"getrs", {48, 73, 1024}},
        {"sygvd", {48, 1, 256}},
        {"gesvd", {48, 48, 256, 1, 1}},
        {"potrf", {48, 1, 1024}},
        {"geqrf", {48, 48, 512}},
        {"getrf", {48, 1, 512}},
        {"orgqr", {48, 48, 512}},
        {"ormqr", {48, 48, 512}},
        {"sygvd", {73, 1, 256}},
        {"gesvd", {73, 73, 256, 1, 1}},
        {"potrf", {73, 1, 1024}},
        {"geqrf", {73, 73, 512}},
        {"getrf", {73, 1, 512}},
        {"orgqr", {73, 73, 512}},
        {"ormqr", {73, 73, 512}},
        {"sygvd", {97, 1, 256}},
        {"gesvd", {97, 97, 256, 1, 1}},
        {"potrf", {97, 1, 1024}},
        {"geqrf", {97, 97, 512}},
        {"getrf", {97, 1, 512}},
        {"orgqr", {97, 97, 512}},
        {"ormqr", {97, 97, 512}},
        {"sygvd", {96, 1, 256}},
        {"gesvd", {96, 96, 256, 1, 1}},
        {"potrf", {96, 1, 1024}},
        {"geqrf", {96, 96, 512}},
        {"getrf", {96, 1, 512}},
        {"orgqr", {96, 96, 512}},
        {"ormqr", {96, 96, 512}}};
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
