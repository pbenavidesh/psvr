#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include "core_kernel.h"
#include "core_smo_solve.h"
// usage: fuzz_drv <mode> <seeds>   modes: nan inf ninf ynan yinf clean
int main(int argc,char**argv){
  std::string mode=argv[1]; int seeds=atoi(argv[2]); int bad=0;
  for(int sd=0;sd<seeds;++sd) for(int k4=0;k4<2;++k4){
    std::mt19937 g(sd); std::normal_distribution<double> nd; std::uniform_int_distribution<int> ui(0,19*3+2);
    const long N=20,p=3; std::vector<double> X(N*p),y(N);
    for(auto&v:X)v=nd(g); for(auto&v:y)v=1+std::abs(nd(g))*5;
    int pos=ui(g)%(N*p);
    if(mode=="nan")X[pos]=NAN; else if(mode=="inf")X[pos]=INFINITY; else if(mode=="ninf")X[pos]=-INFINITY;
    else if(mode=="ynan")y[pos%N]=NAN; else if(mode=="yinf")y[pos%N]=INFINITY;
    std::vector<double> Om(N*N); psvr::kernel_rbf(X.data(),X.data(),N,N,p,1.0,Om.data());
    for(long k=0;k<N;++k)Om[k*N+k]+=1e-6;
    psvr::FitOptions o;o.C=10;o.eps=1;o.block_k4_enabled=k4;
    auto r=psvr::smo_fit(Om.data(),N,y.data(),o);
    bad+= !r.converged;
  }
  std::printf("%s: %d seeds x2 ok, nonconverged=%d\n",mode.c_str(),seeds,bad);
}
