// Dev-only: feed smo_fit an Omega built from X containing NaN/Inf, as R's Model 1 does.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include "core_kernel.h"
#include "core_smo_solve.h"
int main(int argc,char**argv){
  std::string mode = argc>1?argv[1]:"nan";
  int blk = argc>2?atoi(argv[2]):1;
  const long N=20,p=3; std::mt19937 g(1); std::normal_distribution<double> nd;
  std::vector<double> X(N*p), y(N);
  for(auto&v:X) v=nd(g);
  for(auto&v:y) v=1.0+std::abs(nd(g))*5;
  if(mode=="nan") X[2]=NAN; else if(mode=="inf") X[2]=INFINITY;
  std::vector<double> Om(N*N);
  psvr::kernel_rbf(X.data(),X.data(),N,N,p,1.0,Om.data());
  for(long k=0;k<N;++k) Om[k*N+k]+=1e-6;
  psvr::FitOptions o; o.C=10; o.eps=1; o.block_k4_enabled=blk!=0;
  auto r=psvr::smo_fit(Om.data(),N,y.data(),o);
  std::printf("done conv=%d iters=%ld b=%g a0=%g\n",(int)r.converged,(long)r.iterations,r.b,r.alpha[0]);
}
