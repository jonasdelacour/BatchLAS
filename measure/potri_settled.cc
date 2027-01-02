// potri as a caller gets it on a CPU: median of calls 41 to 80 and the sum of the first 40, one line per shape.
// Build: as any program linked to the library.
#include <batchlas/blas/linalg.hh>
#include <batchlas/blas/functions/potri.hh>
#include <chrono>
#include <complex>
#include <cstdio>
#include <algorithm>
#include <random>
#include <vector>
using namespace batchlas; using C=std::chrono::steady_clock;
template<class T> void one(Queue&q,const char*nm,int n,int b){
  Matrix<T> F=Matrix<T>::Identity(n,b),A=Matrix<T>::Identity(n,b); std::mt19937 g(1); std::normal_distribution<float> d;
  for(int i=0;i<b;i++)for(int c=0;c<n;c++){for(int r=c+1;r<n;r++)F(r,c,i)=T(d(g)/n);F(c,c,i)=T(1.5f);}
  UnifiedVector<std::byte> ws(64u<<20); std::vector<double> t; double first=0;
  for(int k=0;k<80;k++){ MatrixView<T,MatrixFormat::Dense>::copy(q,A.view(),F.view()).wait(); auto s=C::now();
    potri<Backend::NETLIB,T>(q,A.view(),Uplo::Lower,false,ws.to_span(),Span<int32_t>{}).wait(); double u=std::chrono::duration<double,std::milli>(C::now()-s).count(); if(k<40)first+=u; else t.push_back(u);}
  std::nth_element(t.begin(),t.begin()+20,t.end()); printf("%s n=%d b=%d settled_ms %.4f first40_ms %.2f\n",nm,n,b,t[20],first); fflush(stdout);}
int main(){ Queue q(Device("cpu"),Backend::NETLIB);
  int s[][2]={{2,230},{7,236},{6,1397},{5,412},{16,856},{23,300},{25,593},{32,800},{94,156},{180,79},{6,10242},{8,11632},{16,377},{3,12674},{4,6483},{11,4827},{18,565},{47,140},{58,254},{78,127},{94,313},{133,58}};
  for(auto&x:s)one<float>(q,"float",x[0],x[1]); for(auto&x:s)one<std::complex<float>>(q,"cfloat",x[0],x[1]); }
