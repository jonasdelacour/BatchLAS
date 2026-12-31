#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
/* logs (n, uplo, H, cholesky factor of S) of every dsygst call to $GVDUMP, then forwards */
static long cnt=0;
void dsygst_(int*it,char*u,int*n,double*A,int*lda,double*B,int*ldb,int*info,long a){
  static void(*real)(int*,char*,int*,double*,int*,double*,int*,int*,long)=0;
  if(!real) real=dlsym(dlopen(getenv("REAL_LAPACK"),RTLD_NOW),"dsygst_");
  char*p=getenv("GVDUMP");
  if(p){char f[512];snprintf(f,512,"%s.%03ld",p,cnt++);FILE*o=fopen(f,"wb");
    double h[2]={*n,*u=='U'||*u=='u'};fwrite(h,8,2,o);
    for(int c=0;c<*n;c++)fwrite(A+(long)c**lda,8,*n,o); for(int c=0;c<*n;c++)fwrite(B+(long)c**ldb,8,*n,o); fclose(o);}
  real(it,u,n,A,lda,B,ldb,info,a);
}
