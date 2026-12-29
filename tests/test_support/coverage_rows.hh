// SPDX-License-Identifier: MIT
#pragma once
// The `reached` rows a callable leaves in the choice-coverage table (linked is not reached: agent
// guide section 9), captured in-process: snapshot, run, diff, restore (src/select/coverage.hh).
#include <batchlas/blas/enums.hh>
#include <batchlas/util/env.hh>

#include <gtest/gtest.h>

#include <src/select/coverage.hh>
#include <src/select/select.hh>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace test_support {

/// Set by the binary's first coverage_lines call (inline: one flag per binary).
inline bool& emission_checked() {
    static bool checked = false;
    return checked;
}

/// One `reached` row of src/select/coverage.cc, by column name.
struct ReachedRow {
    std::string op, scalar, backend, origin, spelling;
    long long m = 0, n = 0, k = 0, batch = 0, calls = 0;
    batchlas::Uplo uplo = batchlas::Uplo::Lower;
    batchlas::Side side = batchlas::Side::Left;
    batchlas::Diag diag = batchlas::Diag::NonUnit;
    batchlas::Transpose trans_a = batchlas::Transpose::NoTrans, trans_b = batchlas::Transpose::NoTrans;
};

/// The `reached`, then `miss`, CSV lines (src/select/coverage.cc's emit() format) `run` records into
/// empty tables, as a fresh process would. Recording is on for the run; the tables and the switch are
/// restored after (an exception in `run` passes through), the calls merged in if recording was on before.
template <typename Run>
std::vector<std::string> captured_lines(Run&& run) {
    struct Restore {
        batchlas::coverage::Snapshot at = batchlas::coverage::snapshot();
        ~Restore() { batchlas::coverage::restore(at); }
    } guard;
    batchlas::coverage::g_dynamic_enabled = true;
    run();
    return batchlas::coverage::rows_since(guard.at);
}

/// One CSV line split on commas (a coverage line has no quoted fields), its newline dropped.
inline std::vector<std::string> csv_fields(const std::string& line) {
    std::vector<std::string> f;
    std::stringstream ss(line.empty() || line.back() != '\n' ? line : line.substr(0, line.size() - 1));
    for (std::string tok; std::getline(ss, tok, ',');) f.push_back(tok);
    return f;
}

/// captured_lines' `reached` rows, parsed by column name.
template <typename Run>
std::vector<ReachedRow> reached_rows(Run&& run) {
    std::vector<ReachedRow> rows;
    for (const std::string& line : captured_lines(std::forward<Run>(run))) {
        if (line.rfind("reached,", 0) != 0) continue;
        const auto f = csv_fields(line);
        if (f.size() < 20) {
            ADD_FAILURE() << "a short coverage row: " << line;
            continue;
        }
        ReachedRow r{f[1], f[2], f[3], f[9], f[10], std::stoll(f[5]), std::stoll(f[6]), std::stoll(f[7]), std::stoll(f[8]),
                     std::stoll(f[11])};
        r.uplo = static_cast<batchlas::Uplo>(std::stoi(f[15]));
        r.side = static_cast<batchlas::Side>(std::stoi(f[16]));
        r.diag = static_cast<batchlas::Diag>(std::stoi(f[17]));
        r.trans_a = static_cast<batchlas::Transpose>(std::stoi(f[18]));
        r.trans_b = static_cast<batchlas::Transpose>(std::stoi(f[19]));
        rows.push_back(r);
    }
    return rows;
}

/// The CoverageRow cases' capture: captured_lines(run) for every caller, and for the binary's first
/// caller `run` once more, first, in an EXPECT_EXIT child (threadsafe: CUDA starts fresh) whose
/// BATCHLAS_COVERAGE_OUT file, the atexit emission, must hold the same `reached` and `miss` lines.
template <typename Run>
std::vector<std::string> coverage_lines(Run&& run) {
    if (!emission_checked()) {
        emission_checked() = true;
        ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = std::string(info->test_suite_name()) + "." + info->name();
        for (char& c : name)
            if (c == '/') c = '_';
        const std::string dir = ::testing::TempDir() + "cov." + name;
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        auto child = [&] {
            const batchlas::ScopedEnvVar cov("BATCHLAS_COVERAGE_OUT", (dir + "/cov").c_str());
            batchlas::coverage::g_dynamic_enabled = true;
            try {
                run();
            } catch (const std::exception& e) {
                std::cerr << "coverage_lines child threw: " << e.what() << "\n";
                std::exit(2);
            }
            std::exit(0);
        };
        EXPECT_EXIT(child(), ::testing::ExitedWithCode(0), "");
        std::vector<std::string> emitted;
        for (const auto& ent : std::filesystem::directory_iterator(dir)) {
            std::ifstream in(ent.path());
            for (std::string line; std::getline(in, line);)
                if (line.rfind("reached,", 0) == 0 || line.rfind("miss,", 0) == 0) emitted.push_back(line + "\n");
        }
        std::filesystem::remove_all(dir);
        auto lines = captured_lines(std::forward<Run>(run));
        std::sort(emitted.begin(), emitted.end());
        auto sorted = lines;
        std::sort(sorted.begin(), sorted.end());
        EXPECT_EQ(emitted, sorted) << "the atexit emission differs from the in-process capture";
        return lines;
    }
    return captured_lines(std::forward<Run>(run));
}

/// Puts the ops' own rules back when a test that called use_rows ends.
struct OrderGuard {
    ~OrderGuard() { batchlas::select::testing::clear_orders(); }
};

/// Ranks `op`'s kernels by `rows`, one "field=value ... | best | next ..." line each: a call takes the row
/// with the fewest different words, then the least summed |log2| distance in the numbers.
inline void use_rows(std::string_view op, const std::string& rows) {
    struct Row {
        std::vector<std::pair<std::string, std::string>> key;
        std::vector<std::string> ranked;
    };
    std::vector<Row> parsed;
    std::istringstream in(rows);
    for (std::string line; std::getline(in, line);) {
        Row r;
        bool ranks = false;
        std::istringstream words(line);
        for (std::string w; words >> w;) {
            const auto eq = w.find('=');
            if (w == "|") ranks = true;
            else if (ranks) r.ranked.push_back(w);
            else r.key.emplace_back(w.substr(0, eq), w.substr(eq + 1));
        }
        parsed.push_back(std::move(r));
    }
    batchlas::select::testing::set_order(op, [parsed](std::string_view, const batchlas::select::Key& key) {
        const Row* best = nullptr;
        std::pair<int, double> least;
        for (const Row& r : parsed) {
            std::pair<int, double> d{0, 0.0};
            for (const auto& [name, value] : r.key) {
                const auto f = std::find_if(key.begin(), key.end(), [&](const auto& k) { return k.name == name; });
                if (f == key.end()) throw std::logic_error("use_rows: the key has no field " + name);
                if (std::isdigit(static_cast<unsigned char>(value[0])))
                    d.second += std::abs(std::log2(std::stod(f->value) / std::stod(value)));
                else d.first += f->value != value;
            }
            if (!best || d < least) best = &r, least = d;
        }
        return best->ranked;
    });
}

/// The first `op` select-trace line (`<op> ... -> <choice> ...`) `run` prints with the trace on, or
/// `<no <op> trace line in: ...>`; `all` receives the whole captured stderr.
template <typename F>
std::string traced_line(const std::string& op, F&& run, std::string* all = nullptr) {
    const batchlas::ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", "1");
    ::testing::internal::CaptureStderr();
    try {
        run();
    } catch (...) {
        (void)::testing::internal::GetCapturedStderr();
        throw;
    }
    const std::string err = ::testing::internal::GetCapturedStderr();
    if (all) *all = err;
    const std::string prefix = op + " ";
    std::istringstream in(err);
    for (std::string line; std::getline(in, line);)
        if (line.rfind(prefix, 0) == 0 && line.find(" -> ") != std::string::npos) return line;
    return "<no " + op + " trace line in: " + err + ">";
}

/// The choice traced_line's line names (the word after ` -> `), or the line itself if it has none.
template <typename F>
std::string traced_choice(const std::string& op, F&& run, std::string* all = nullptr) {
    const std::string line = test_support::traced_line(op, std::forward<F>(run), all);
    const auto arrow = line.find(" -> ");
    if (arrow == std::string::npos) return line;
    const std::string tail = line.substr(arrow + 4);
    return tail.substr(0, tail.find(' '));
}

}  // namespace test_support
