#include <src/ops/geev/kernels/hqr.hh>
#include <lapacke.h>
#include <complex>
#include <random>
#include <iostream>
#include <vector>
#include <algorithm>
using namespace batchlas; using namespace batchlas::ops::geev;
template<class S> using Dv = typename sycl_device::DevMap<S>::type;
template<class S, device::Mem M> class K;
template<class S, device::Mem M>
void launch(sycl::queue& q, const S* ap, Cx<decltype(std::abs(S{}))>* w, int* info, int n, int batch, int wg){
  using D=Dv<S>; using R=decltype(std::abs(S{}));
  const D* A=reinterpret_cast<const D*>(ap); const std::ptrdiff_t ld=n|1;
  D* work = M==device::Mem::Local? nullptr : sycl::malloc_device<D>(size_t(ld)*n*batch,q);
  q.submit([&](sycl::handler&h){
    sycl::local_accessor<D,1> slm(sycl::range<1>(M==device::Mem::Local? ld*n:1),h);
    h.parallel_for<K<S,M>>(sycl::nd_range<1>(size_t(batch)*wg,wg),[=](sycl::nd_item<1> it){
      const std::ptrdiff_t b=it.get_group(0);
      const device::RtGroup<> g(it);
      D* t; if constexpr(M==device::Mem::Local) t=&slm[0]; else t=work+b*ld*n;
      const Hqr<D,M> H{g,g.lid(),g.width(),t,ld,w+b*n,n};
      R m=0;
      for(std::ptrdiff_t k=H.lid;k<std::ptrdiff_t(n)*n;k+=H.width){ const D x=A[b*n*n+k]; H.S(k%n,k/n)=x; const R c=cabs1(x); m=dev_isfinite(x)?sycl::fmax(m,c):std::numeric_limits<R>::infinity(); }
      m=H.max(m); H.sync();
      const int st=H.run(m); if(H.lid==0) info[b]=st;
    });
  }).wait_and_throw();
  if(work) sycl::free(work,q);
}
inline void ref(int n,float*a,std::complex<float>*w){std::vector<float> r(n),i(n);LAPACKE_sgeev(102,'N','N',n,a,n,r.data(),i.data(),0,1,0,1);for(int k=0;k<n;k++)w[k]={r[k],i[k]};}
inline void ref(int n,double*a,std::complex<double>*w){std::vector<double> r(n),i(n);LAPACKE_dgeev(102,'N','N',n,a,n,r.data(),i.data(),0,1,0,1);for(int k=0;k<n;k++)w[k]={r[k],i[k]};}
inline void ref(int n,std::complex<double>*a,std::complex<double>*w){LAPACKE_zgeev(102,'N','N',n,(lapack_complex_double*)a,n,(lapack_complex_double*)w,0,1,0,1);}
template<class S> struct Up; template<> struct Up<float>{using t=double;};template<> struct Up<double>{using t=double;};template<class R> struct Up<std::complex<R>>{using t=std::complex<double>;};
template<class R> double match(int n,const std::complex<R>*x,std::vector<std::complex<double>> y){ double e=0; for(int k=0;k<n;k++){ double b=1e300;int bi=-1; for(int j=0;j<(int)y.size();j++){double d=std::abs(std::complex<double>(x[k])-y[j]); if(!(d>=b)){b=d;bi=j;}} e=std::max(e,b); if(std::isnan(b))return NAN; y.erase(y.begin()+bi);} return e;}

#include <chrono>
// time and check: n, batch, wg, placement
template<class S> void bench(sycl::queue&q,const char*nm,int n,int batch,std::vector<int> wgs){
  using R=decltype(std::abs(S{})); constexpr bool c=!std::is_same_v<S,R>;
  std::mt19937 rng(1); std::normal_distribution<double> N;
  std::vector<S> h(size_t(n)*n*batch); for(auto&x:h){ if constexpr(c) x=S(N(rng),N(rng)); else x=S(N(rng)); }
  S*a=sycl::malloc_device<S>(h.size(),q); q.memcpy(a,h.data(),h.size()*sizeof(S)).wait();
  auto*w=sycl::malloc_device<Cx<R>>(size_t(n)*batch,q); int*info=sycl::malloc_device<int>(batch,q);
  const size_t slm=q.get_device().get_info<sycl::info::device::local_mem_size>();
  for(int mode=0;mode<2;mode++) for(int wg:wgs){
    if(mode==0 && size_t(n|1)*n*sizeof(S)+4096>slm) continue;
    if(mode==1 && n<48) continue;
    double best=1e9, first=0;
    try{ for(int r=0;r<6;r++){ auto t0=std::chrono::steady_clock::now();
      if(mode==0) launch<S,device::Mem::Local>(q,a,w,info,n,batch,wg); else launch<S,device::Mem::Global>(q,a,w,info,n,batch,wg);
      double t=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count(); if(!r)first=t; else best=std::min(best,t); if(t>3000){best=std::min(best,t);break;} }
    }catch(std::exception&e){ printf("%s n=%d wg=%d mode=%d FAILED %s\n",nm,n,wg,mode,e.what()); continue; }
    std::vector<Cx<R>> hw(size_t(n)*batch); std::vector<int> hi(batch); q.memcpy(hw.data(),w,hw.size()*sizeof(hw[0])).wait(); q.memcpy(hi.data(),info,batch*sizeof(int)).wait();
    int bad=0; for(int x:hi) bad+=x!=0; double e=0;
    for(int b=0;b<batch;b+=std::max(1,batch/8)){ using U=typename Up<S>::t; std::vector<U> d(h.begin()+size_t(b)*n*n,h.begin()+size_t(b+1)*n*n); std::vector<std::complex<double>> r(n); ref(n,d.data(),r.data());
      e=std::max(e,match(n,(std::complex<R>*)(hw.data()+size_t(b)*n),r)/n/std::numeric_limits<R>::epsilon()); }
    printf("%s n=%3d batch=%6d %s wg=%3d best %9.3f ms (first %9.1f) bad %d err/eps/n %.2g\n",nm,n,batch,mode?"global":"slm   ",wg,best,first,bad,e); fflush(stdout);
  }
  sycl::free(a,q);sycl::free(w,q);sycl::free(info,q);
}
int main(int argc,char**argv){ sycl::queue q{sycl::property::queue::in_order{}}; printf("%s\n",q.get_device().get_info<sycl::info::device::name>().c_str());
  const int s=argc>1?atoi(argv[1]):1;
  for(auto [n,b]:std::vector<std::pair<int,int>>{{4,65536},{8,32768},{16,16384},{32,8192},{48,4096},{64,2048},{96,1024},{128,512},{256,128}}){
    std::vector<int> W= n<=32? std::vector<int>{32}: n<=64? std::vector<int>{32,64}: std::vector<int>{32,64,128};
    b=std::max(8,b/s); bench<float>(q,"f",n,b,W); if(argc>2) continue; bench<double>(q,"d",n,b,W); bench<std::complex<float>>(q,"c",n,b,W); bench<std::complex<double>>(q,"z",n,b,W); } }
