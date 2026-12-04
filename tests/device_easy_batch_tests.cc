// SPDX-License-Identifier: MIT
// device_easy_batch_tests: batch.hh, sparse_batch.hh and usm_batch.hh. A[b] must be the operand
// the hand-written spelling builds, so the references are the host index formula (addresses) and
// the hand-written kernel (routine results, compared bit for bit).
// Guards (agent-guide section 8): ld = m + 3 and a stride gap past ld * n (non-natural strides);
// inc = 3; complex data; the ld padding and stride gap NaN-poisoned and required unchanged;
// potrf on the packed Reg<8> tier at batch 1029 (dead slots in the last work-group, >= 1024);
// getrs with a non-square B and ipiv; spmm with padded nz and row-offset strides.
// Red set (made once, 2026-12-03, Apple M5 / AdaptiveCpp Metal): BatchMat::operator[] at
// p + b * (stride - 1) failed every case but the owners one, float and complex<float>;
// batch_square_mat(p, n, ld, stride) storing stride - 1 failed the host case, the addresses
// and potrf, float and complex<float>. RTX 4090 / DPC++ CUDA: upload and download without
// q_.wait() failed UploadAndDownloadOrderAfterQueuedKernels in 5 of 5 runs.
#include <tests/device_core_common.hh>
#include <batchlas/device/batch.hh>
#include <batchlas/device/lapack.hh>
#include <batchlas/device/sparse_batch.hh>
#include <batchlas/device/sparse_run.hh>
#include <batchlas/device/usm_batch.hh>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

using namespace device_core_test;
namespace dv = batchlas::device;

namespace {

template <class T> T poison() {
    using R = real_of<T>;
    constexpr R q = std::numeric_limits<R>::quiet_NaN();
    if constexpr (is_cplx<T>) return T(q, q);
    else return T(q);
}
template <class V> concept has_inc = requires(V v) { v.inc; };
template <class T> T cj(T v) {
    if constexpr (is_cplx<T>) return std::conj(v);
    else return v;
}
template <class T> bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

TEST(DeviceEasyBatchHost, DescriptorsAreTheHandWrittenOperands) {
    using M = dv::BatchMat<float>;
    static_assert(std::is_trivially_copyable_v<M> && std::is_trivially_copyable_v<dv::BatchMat<const double, true>>);
    static_assert(std::is_trivially_copyable_v<dv::BatchVec<int>> && std::is_trivially_copyable_v<dv::BatchVec<float, dv::Dyn>>);
    static_assert(std::is_trivially_copyable_v<dv::BatchCsr<const float>>);
    static_assert(std::is_same_v<decltype(std::declval<M>()[0]), decltype(dv::mat(std::declval<float*>(), 1, 1, 1))>);
    static_assert(std::is_same_v<decltype(std::declval<dv::BatchMat<const float>>()[0]), decltype(dv::mat(std::declval<const float*>(), 1, 1, 1))>);
    static_assert(std::is_same_v<decltype(std::declval<dv::BatchVec<int>>()[dv::MatrixSlot{}]), decltype(dv::vec(std::declval<int*>(), 1))>);
    static_assert(std::is_same_v<decltype(std::declval<dv::BatchVec<float, dv::Dyn>>()[0]), decltype(dv::vec(std::declval<float*>(), 1, 1))>);
    static_assert(std::is_same_v<decltype(std::declval<dv::BatchCsr<const float>>()[0]), dv::CsrItem<const float>>);
    static_assert(sizeof(M::stride) == 8 && sizeof(dv::BatchVec<float, dv::Dyn>::stride) == 8 && sizeof(dv::BatchCsr<float>::nz_stride) == 8,
                  "matrix and strided-vector item offsets are formed in 64 bits");
    static_assert(sizeof(dv::BatchVec<int>::stride) == sizeof(int), "a contiguous vector's b * stride is an int product, as vec(p + b * n, n)");
    // n and ld share one aligned 8-byte slot, so DPC++ loads them as a pair like two captured ints.
    static_assert(offsetof(M, n) % 8 == 0 && offsetof(M, ld) == offsetof(M, n) + sizeof(int));
    // The kernel argument of a contiguous batch is pointer, n and stride: no unused inc.
    struct UnitArgs { int* p; int n; int stride; };
    struct DynArgs { float* p; int n; int inc; std::ptrdiff_t stride; };
    static_assert(sizeof(dv::BatchVec<int>) == sizeof(UnitArgs) && sizeof(dv::BatchVec<float, dv::Dyn>) == sizeof(DynArgs));
    static_assert(!has_inc<dv::BatchVec<int>> && has_inc<dv::BatchVec<float, dv::Dyn>>);
    static_assert(std::is_convertible_v<dv::BatchVec<int>, dv::BatchVec<const int>> &&
                  std::is_convertible_v<dv::BatchVec<float, dv::Dyn>, dv::BatchVec<const float, dv::Dyn>>);
    static_assert(!std::is_convertible_v<dv::BatchMat<const float>, dv::BatchMat<float>>);
    static_assert(std::is_convertible_v<dv::BatchMat<float, true>, dv::BatchMat<const float, true>>);

    constexpr int m = 5, n = 4, ld = m + 3, batch = 3;
    constexpr long gap = 7, stride = long(ld) * n + gap;
    std::vector<float> buf(stride * batch);
    float* p = buf.data();
    const auto A = dv::batch_mat(p, m, n, ld, stride);
    const auto D = dv::batch_mat(p, m, n, ld);
    EXPECT_EQ(D.stride, long(ld) * n);
    EXPECT_EQ(A.elements(batch), std::size_t(stride * batch));
    const auto S = dv::batch_mat(p, n, n, ld, stride).square();
    const auto Q = dv::batch_square_mat(p, n, ld, stride);
    const auto Qd = dv::batch_square_mat(p, n, ld);
    static_assert(std::is_same_v<std::remove_const_t<decltype(Q)>, dv::BatchMat<float, true>> &&
                  std::is_same_v<std::remove_const_t<decltype(S)>, dv::BatchMat<float, true>>);
    EXPECT_EQ(Q.m, n);
    EXPECT_EQ(Qd.stride, long(ld) * n);
    const dv::BatchMat<const float> C = A;
    for (int b = 0; b < batch; ++b) {
        EXPECT_EQ(Q[b].p, p + b * stride);
        EXPECT_EQ(Qd[b].p, p + b * long(ld) * n);
        EXPECT_EQ(Q[b].rows(), n);
        EXPECT_EQ(Q[b].cols(), n);
        EXPECT_EQ(A[b].p, p + b * stride);
        EXPECT_EQ((A[dv::MatrixSlot{b, true}].p), p + b * stride);
        EXPECT_EQ(C[b].p, p + b * stride);
        EXPECT_EQ(A[b].rows(), m);
        EXPECT_EQ(A[b].cols(), n);
        EXPECT_EQ(int(A[b].ld), ld);
        EXPECT_EQ(S[b].rows(), n);
        EXPECT_EQ(D[b].p, p + b * long(ld) * n);
        const auto r = Q.rhs(A, b), rs = Q.rhs(A, dv::MatrixSlot{b, true});
        static_assert(std::is_same_v<decltype(Q.rhs(C, b)), decltype(dv::mat(std::declval<const float*>(), 1, 1, 1))>);
        EXPECT_EQ(r.p, A[b].p);
        EXPECT_EQ(rs.p, A[b].p);
        EXPECT_EQ(r.rows(), n) << "rhs takes the rows of the batch it solves against";
        EXPECT_EQ(r.cols(), n);
        EXPECT_EQ(int(r.ld), ld);
        EXPECT_EQ(A.rhs(D, b).rows(), m);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) EXPECT_EQ(A.index(i, j, b), std::size_t(b * stride + j * ld + i));
    }
    constexpr int nv = 6, inc = 3;
    constexpr long vs = long(nv) * inc + 2;
    const auto X = dv::batch_vec(p, nv, vs, inc);
    const auto Y = dv::batch_vec(p, nv);
    EXPECT_EQ(Y.stride, nv);
    EXPECT_EQ(Y.elements(batch), std::size_t(nv * batch));
    for (int b = 0; b < batch; ++b) {
        EXPECT_EQ(X[b].p, p + b * vs);
        EXPECT_EQ(int(X[b].inc), inc);
        EXPECT_EQ(X.index(2, b), std::size_t(b * vs + 2 * inc));
        EXPECT_EQ(Y[b].p, p + b * nv);
    }
    const int col[1] = {0}, ro[1] = {0};
    const auto Z = dv::batch_csr<const float>(p, col, ro, 11, 9, 4, 6);
    const auto z = Z[2];
    EXPECT_EQ(z.val, p);
    EXPECT_EQ(z.nz_base, 22);
    EXPECT_EQ(z.ro_base, 18);
    EXPECT_EQ(z.rows(), 4);
    EXPECT_EQ(z.cols(), 6);
}

template <class Scalar> class DeviceEasyBatchTest : public DeviceCoreTest<Scalar> {};
TYPED_TEST_SUITE(DeviceEasyBatchTest, AllTypes);

// Every element address of A[b], batch_square_mat(...)[s], x[b] (inc 3), y[b] and the CSR
// item's two bases, written by the device as an offset from the batch's base, against host
// index maths.
TYPED_TEST(DeviceEasyBatchTest, ItemAddressesMatchHostIndexMath) {
    using T = TypeParam;
    auto& d = this->dev;
    constexpr int batch = 9, m = 5, n = 4, ld = m + 3, nv = 6, inc = 3;
    constexpr long stride = long(ld) * n + 5, vs = long(nv) * inc + 2;
    constexpr int per = 2 * m * n + 2 * nv + 2;
    T* a = d.template alloc<T>(stride * batch, T(0));
    T* v = d.template alloc<T>(vs * batch, T(0));
    int* col = d.template alloc<int>(1, 0);
    auto* off = d.template alloc<std::int64_t>(std::size_t(per) * batch, -1);
    const auto A = dv::batch_mat(a, m, n, ld, stride);
    const auto S = dv::batch_square_mat(a, m, ld, stride);
    const auto X = dv::batch_vec(v, nv, vs, inc);
    const auto Y = dv::batch_vec(v, nv, vs);
    const auto Z = dv::batch_csr(v, col, col, vs, 7, m, n);
    d.q().parallel_for(sycl::range<1>(batch), [=](sycl::item<1> it) {
         const int b = int(it.get_linear_id());
         const dv::MatrixSlot s{b, true};
         std::int64_t* o = off + std::size_t(per) * b;
         for (int j = 0; j < n; ++j)
             for (int i = 0; i < m; ++i) {
                 *o++ = &A[b](i, j) - a;
                 *o++ = &S[s](i, j % m) - a;
             }
         for (int i = 0; i < nv; ++i) {
             *o++ = &X[b](i) - v;
             *o++ = &Y[s](i) - v;
         }
         *o++ = Z[b].nz_base;
         *o++ = Z[s].ro_base;
     }).wait_and_throw();
    const auto got = d.down(off, std::size_t(per) * batch);
    for (int b = 0; b < batch; ++b) {
        std::size_t k = std::size_t(per) * b;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                EXPECT_EQ(got[k++], b * stride + j * ld + i) << "A " << i << "," << j << " item " << b;
                EXPECT_EQ(got[k++], b * stride + (j % m) * ld + i) << "square " << i << "," << j << " item " << b;
            }
        for (int i = 0; i < nv; ++i) {
            EXPECT_EQ(got[k++], b * vs + i * inc) << "x " << i << " item " << b;
            EXPECT_EQ(got[k++], b * vs + i) << "y " << i << " item " << b;
        }
        EXPECT_EQ(got[k++], b * vs) << "csr nz_base item " << b;
        EXPECT_EQ(got[k++], b * 7) << "csr ro_base item " << b;
    }
}

// potrf on the packed Reg<8> tier, batch 1029: hand-written mat(a + s.b * stride, ...) and
// batch_square_mat(...)[s] must leave every byte of the batch, padding included, the same.
TYPED_TEST(DeviceEasyBatchTest, PotrfRegPackedSpellingsAgreeBitForBit) {
    using T = TypeParam;
    using R = real_of<T>;
    auto& d = this->dev;
    using PotrfRoutine = dv::routine::potrf<Uplo::Lower>;
    using Potrf = dv::launch<PotrfRoutine, dv::tier::Reg<8>, T>;
    static_assert(Potrf::per_group > 1, "the packed tier");
    constexpr int n = 5, ld = n + 3, batch = 1029;
    constexpr long stride = long(ld) * n + 7;
    ASSERT_NE(batch % Potrf::per_group, 0) << "the last work-group must hold dead slots";
    std::vector<T> h(std::size_t(stride) * batch, poison<T>());
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const T lo = val<T>(std::uint64_t(b) * 64 + std::uint64_t(std::max(i, j)) * 8 + std::min(i, j));
                h[b * stride + j * ld + i] = i == j ? T(R(2 * n) + std::abs(lo)) : (i > j ? lo : cj(lo));
            }
    const auto sz = Potrf::buffer_size(n);
    ASSERT_EQ(sz.global_bytes, 0u);
    std::vector<T> out[2];
    std::vector<int> info[2];
    for (int e = 0; e < 2; ++e) {
        T* a = d.up(h);
        int* io = d.template alloc<int>(batch, -1);
        const auto A = dv::batch_square_mat(a, n, ld, stride);
        d.q().submit([&](sycl::handler& cgh) {
             auto slm = dv::local_workspace<Potrf>(cgh, sz);
             if (e == 0)
                 cgh.parallel_for(Potrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {
                     const auto ex = Potrf::exec(it);
                     const auto s = Potrf::slot(it, batch);
                     const auto M = dv::mat(a + s.b * stride, n, n, ld);
                     const int r = Potrf::run(ex, M, Potrf::workspace(it, slm, nullptr, sz), s.live);
                     if (s.live && ex.leader()) io[s.b] = r;
                 });
             else
                 cgh.parallel_for(Potrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {
                     const auto ex = Potrf::exec(it);
                     const auto s = Potrf::slot(it, batch);
                     const int r = Potrf::run(ex, A[s], Potrf::workspace(it, slm, nullptr, sz), s.live);
                     if (s.live && ex.leader()) io[s.b] = r;
                 });
         }).wait_and_throw();
        out[e] = d.down(a, h.size());
        info[e] = d.down(io, batch);
    }
    for (int b = 0; b < batch; ++b) ASSERT_EQ(info[0][b], 0) << "item " << b;
    EXPECT_FALSE(same_vec(out[0], h)) << "the factorization ran";
    for (std::size_t k = 0; k < h.size(); ++k)
        if (k % stride >= std::size_t(ld) * n || int(k % stride % ld) >= n) ASSERT_TRUE(same_bits(out[0][k], h[k])) << "padding written at " << k;
    EXPECT_TRUE(same_vec(out[0], out[1])) << "A[s] and the hand-written operand differ";
    EXPECT_TRUE(same_vec(info[0], info[1]));
}

// getrf + getrs (Blocked<32>), non-square B, ipiv: hand-written pointers and malloc_device
// against UsmBatchMat / UsmBatchVec owners and their views.
TYPED_TEST(DeviceEasyBatchTest, GetrsOwnersAndViewsAgreeBitForBit) {
    using T = TypeParam;
    auto& d = this->dev;
    using GetrsRoutine = dv::routine::getrs<Transpose::NoTrans>;
    using Getrs = dv::launch<GetrsRoutine, dv::tier::Blocked<32>, T>;
    using Getrf = dv::launch<dv::routine::getrf, dv::tier::Blocked<32>, T>;
    constexpr int n = 7, nrhs = 3, batch = 37, lda = n + 3, ldb = n + 1;
    constexpr long sa = long(lda) * n, sb = long(ldb) * nrhs;
    std::vector<T> ha(std::size_t(sa) * batch, poison<T>()), hb(std::size_t(sb) * batch, poison<T>());
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                ha[b * sa + j * lda + i] = (i == (j + 1) % n ? T(4) : T(0)) + val<T>(std::uint64_t(b) * 97 + j * 11 + i) * T(real_of<T>(0.25));
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[b * sb + j * ldb + i] = val<T>(500000 + std::uint64_t(b) * 31 + j * 9 + i);
    }
    const std::vector<int> neg(std::size_t(n) * batch, -1);
    const auto sz = Getrs::buffer_size(n);
    const std::size_t gbytes = sz.global_bytes * batch;
    std::byte* gws = gbytes ? d.template alloc<std::byte>(gbytes, std::byte{0}) : nullptr;

    T* a = d.up(ha);
    T* x = d.up(hb);
    int* ipiv = d.up(neg);
    int* io = d.template alloc<int>(batch, -1);
    d.q().submit([&](sycl::handler& cgh) {
         auto slm = dv::local_workspace<Getrs>(cgh, sz);
         cgh.parallel_for(Getrs::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Getrs::sg_size) {
             const auto ex = Getrs::exec(it);
             const auto s = Getrs::slot(it, batch);
             const auto ws = Getrs::workspace(it, slm, gws, sz);
             const auto A = dv::mat(a + s.b * sa, n, n, lda);
             const auto P = dv::vec(ipiv + s.b * n, n);
             const int r = Getrf::run(ex, A, P, ws, s.live);
             Getrs::run(ex, A, P, dv::mat(x + s.b * sb, n, nrhs, ldb), ws, s.live);
             if (s.live && ex.leader()) io[s.b] = r;
         });
     }).wait_and_throw();

    auto A = dv::UsmBatchMat<T>::square(d.q(), batch, n, lda);
    dv::UsmBatchMat<T> X(d.q(), batch, n, nrhs, ldb);
    dv::UsmBatchVec<int> P(d.q(), batch, n), I(d.q(), batch, 1);
    ASSERT_EQ(A.size(), ha.size());
    ASSERT_EQ(X.view().index(2, 1, 3), std::size_t(3 * sb + ldb + 2));
    A.upload(ha);
    X.upload(hb);
    P.upload(neg);
    I.upload(std::vector<int>(batch, -1));
    const auto av = A.view();
    static_assert(std::is_same_v<std::remove_const_t<decltype(av)>, dv::BatchMat<T, true>>);
    const auto xv = X.view();
    const auto pv = P.view();
    const auto iv = I.view();
    d.q().submit([&](sycl::handler& cgh) {
         auto slm = dv::local_workspace<Getrs>(cgh, sz);
         cgh.parallel_for(Getrs::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Getrs::sg_size) {
             const auto ex = Getrs::exec(it);
             const auto s = Getrs::slot(it, batch);
             const auto ws = Getrs::workspace(it, slm, gws, sz);
             const int r = Getrf::run(ex, av[s], pv[s], ws, s.live);
             Getrs::run(ex, av[s], pv[s], av.rhs(xv, s), ws, s.live);
             if (s.live && ex.leader()) iv[s](0) = r;
         });
     }).wait_and_throw();

    const auto info = d.down(io, batch);
    for (int b = 0; b < batch; ++b) ASSERT_EQ(info[b], 0) << "item " << b;
    const auto xh = d.down(x, hb.size());
    EXPECT_FALSE(same_vec(xh, hb)) << "the solve ran";
    EXPECT_TRUE(same_vec(xh, X.download())) << "X";
    EXPECT_TRUE(same_vec(d.down(a, ha.size()), A.download())) << "LU";
    EXPECT_TRUE(same_vec(d.down(ipiv, neg.size()), P.download())) << "ipiv";
    EXPECT_TRUE(same_vec(info, I.download())) << "info";
}

// spmm: CsrItem built by hand against batch_csr<const T>(...)[s], B and C through batch_mat.
TYPED_TEST(DeviceEasyBatchTest, SpmmCsrSpellingsAgreeBitForBit) {
    using T = TypeParam;
    auto& d = this->dev;
    using SpmmRoutine = dv::routine::spmm<Transpose::NoTrans, Transpose::NoTrans>;
    using Spmm = dv::launch<SpmmRoutine, dv::tier::Blocked<64 / int(sizeof(T))>, T>;
    constexpr int m = 9, k = 7, n = 5, batch = 33, ro_stride = m + 2, ldb = k + 3, ldc = m + 2;
    constexpr long sb = long(ldb) * n, sc = long(ldc) * n;
    std::vector<std::vector<int>> cols(batch), offs(batch, std::vector<int>(1, 0));
    std::size_t nz_stride = 0;
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < k; ++c)
                if ((3 * r + 5 * c + b) % 7 < 2 || c == r % k) cols[b].push_back(c);
            offs[b].push_back(int(cols[b].size()));
        }
        nz_stride = std::max(nz_stride, cols[b].size() + 3);
    }
    std::vector<T> hval(nz_stride * batch, poison<T>());
    std::vector<int> hcol(nz_stride * batch, -1), hro(std::size_t(ro_stride) * batch, -1);
    for (int b = 0; b < batch; ++b) {
        for (std::size_t p = 0; p < cols[b].size(); ++p) {
            hval[b * nz_stride + p] = val<T>(std::uint64_t(b) * 1000 + p);
            hcol[b * nz_stride + p] = cols[b][p];
        }
        for (int r = 0; r <= m; ++r) hro[std::size_t(b) * ro_stride + r] = offs[b][r];
    }
    const auto hb = vals<T>(std::size_t(sb) * batch, 71), hc = vals<T>(std::size_t(sc) * batch, 72);
    const T* val_d = d.up(hval);
    const int* col = d.up(hcol);
    const int* ro = d.up(hro);
    const T* bm = d.up(hb);
    const T alpha = val<T>(3), beta = val<T>(4);
    std::vector<T> got[2];
    for (int e = 0; e < 2; ++e) {
        T* cm = d.up(hc);
        const auto A = dv::batch_csr(val_d, col, ro, std::int64_t(nz_stride), ro_stride, m, k);
        const auto B = dv::batch_mat(bm, k, n, ldb);
        const auto C = dv::batch_mat(cm, m, n, ldc);
        d.q().submit([&](sycl::handler& cgh) {
             if (e == 0)
                 cgh.parallel_for(Spmm::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Spmm::sg_size) {
                     const auto ex = Spmm::exec(it);
                     const auto s = Spmm::slot(it, batch);
                     const dv::CsrItem<const T> Ai{val_d, col, ro, std::int64_t(s.b) * std::int64_t(nz_stride), std::int64_t(s.b) * ro_stride, m, k};
                     (void)Spmm::run(ex, alpha, Ai, dv::mat(bm + s.b * sb, k, n, ldb), beta, dv::mat(cm + s.b * sc, m, n, ldc));
                 });
             else
                 cgh.parallel_for(Spmm::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Spmm::sg_size) {
                     const auto ex = Spmm::exec(it);
                     const auto s = Spmm::slot(it, batch);
                     (void)Spmm::run(ex, alpha, A[s], B[s], beta, C[s]);
                 });
         }).wait_and_throw();
        got[e] = d.down(cm, hc.size());
    }
    EXPECT_FALSE(same_vec(got[0], hc)) << "the product ran";
    EXPECT_TRUE(same_vec(got[0], got[1])) << "batch_csr(...)[s] and the hand-written CsrItem differ";
}

TEST(DeviceEasyBatchOwners, UploadDownloadMoveAndRefusals) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device visible";
    constexpr int batch = 4, m = 3, n = 2, ld = m + 2;
    std::vector<float> h(std::size_t(ld) * n * batch);
    for (std::size_t k = 0; k < h.size(); ++k) h[k] = float(k) + 0.5f;
    dv::UsmBatchMat<float> A(d.q(), batch, m, n, ld);
    EXPECT_EQ(A.batch(), batch);
    EXPECT_EQ(A.size(), h.size());
    EXPECT_EQ(A.view().p, A.data());
    EXPECT_EQ(A.view().stride, long(ld) * n);
    A.upload(h);
    EXPECT_TRUE(same_vec(A.download(), h));
    dv::UsmBatchMat<float> B = std::move(A);
    EXPECT_EQ(A.data(), nullptr);
    EXPECT_EQ(A.size(), 0u);
    EXPECT_TRUE(A.download().empty());
    EXPECT_TRUE(same_vec(B.download(), h));
    dv::UsmBatchMat<float> C(d.q(), 1, 1, 1);
    C = std::move(B);
    EXPECT_TRUE(same_vec(C.download(), h));
    EXPECT_EQ(C.view().ld, ld);
    dv::UsmBatchMat<float> E(d.q(), 2, 4, 3);
    EXPECT_EQ(E.view().ld, 4);
    EXPECT_EQ(E.size(), 24u);
    auto Sq = dv::UsmBatchMat<float>::square(d.q(), 2, 3);
    static_assert(std::is_same_v<decltype(Sq.view()), dv::BatchMat<float, true>>);
    EXPECT_EQ(Sq.view().ld, 3);
    EXPECT_EQ(Sq.view().stride, 9);
    EXPECT_EQ(dv::UsmBatchMat<float>::square(d.q(), 2, 3, 5).size(), 30u);
    EXPECT_THROW((dv::UsmBatchMat<float, true>(d.q(), 2, 3, 4)), batchlas::invalid_argument);
    EXPECT_THROW(dv::UsmBatchMat<float>::square(d.q(), 2, 3, 2), batchlas::invalid_argument);
    dv::UsmBatchVec<int> V(d.q(), 0, 5);
    EXPECT_EQ(V.data(), nullptr);
    EXPECT_TRUE(V.download().empty());
    EXPECT_THROW(dv::UsmBatchMat<float>(d.q(), batch, m, n, m - 1), batchlas::invalid_argument);
    EXPECT_THROW(dv::UsmBatchMat<float>(d.q(), -1, m, n), batchlas::invalid_argument);
    EXPECT_THROW(dv::UsmBatchVec<int>(d.q(), 1 << 16, 1 << 15), batchlas::invalid_argument) << "b * n would overflow the int offset";
    EXPECT_NO_THROW(dv::UsmBatchVec<int>(d.q(), 0, std::numeric_limits<int>::max()));
    EXPECT_THROW(dv::UsmBatchVec<int>(d.q(), batch, -2), batchlas::invalid_argument);
    EXPECT_THROW(C.upload(std::vector<float>(h.size() - 1)), batchlas::invalid_argument);
    static_assert(!std::is_copy_constructible_v<dv::UsmBatchMat<float>> && !std::is_copy_assignable_v<dv::UsmBatchVec<int>>);
    static_assert(std::is_nothrow_move_constructible_v<dv::UsmBatchMat<float>>);
}

// upload and download order after work already submitted to an out-of-order queue: a slow
// kernel writes X (download must see its result) and then reads X into Y while X is
// re-uploaded (the kernel must read the old contents). AdaptiveCpp Metal ran these in order
// even without the waits (2026-12-03), so this guard can only fail on a backend that overlaps.
TEST(DeviceEasyBatchOwners, UploadAndDownloadOrderAfterQueuedKernels) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device visible";
    sycl::queue q(d.q().get_context(), d.q().get_device());
    ASSERT_FALSE(q.is_in_order());
    constexpr int batch = 64, n = 256, spin = 200000;
    dv::UsmBatchVec<float> X(q, batch, n), Y(q, batch, n);
    X.upload(std::vector<float>(X.size(), 0.0f));
    Y.upload(std::vector<float>(Y.size(), 0.0f));
    const auto x = X.view();
    const auto y = Y.view();
    auto slow = [](int i) {
        float acc = 0;
        for (int k = 0; k < spin + i % 2; ++k) acc = acc * 0.999999f + 1e-7f;
        return acc < -1.0f ? 1.0f : 0.0f;  // never true; keeps the loop
    };
    q.parallel_for(sycl::range<1>(batch * n), [=](sycl::item<1> it) {
        const int i = int(it.get_linear_id());
        x[i / n](i % n) = 1.0f + slow(i);
    });
    const auto got = X.download();
    EXPECT_EQ(std::count(got.begin(), got.end(), 1.0f), std::ptrdiff_t(got.size())) << "download read before the kernel's writes";
    q.parallel_for(sycl::range<1>(batch * n), [=](sycl::item<1> it) {
        const int i = int(it.get_linear_id());
        y[i / n](i % n) = x[i / n](i % n) + slow(i);
    });
    X.upload(std::vector<float>(X.size(), 7.0f));
    const auto ys = Y.download();
    EXPECT_EQ(std::count(ys.begin(), ys.end(), 1.0f), std::ptrdiff_t(ys.size())) << "upload overwrote X under a kernel still reading it";
    const auto xs = X.download();
    EXPECT_EQ(std::count(xs.begin(), xs.end(), 7.0f), std::ptrdiff_t(xs.size()));
}

}  // namespace
