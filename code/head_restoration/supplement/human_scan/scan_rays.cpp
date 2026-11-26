#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void sample(int m,const double*d,int nf,const double*tri,double*out){
 for(int k=0;k<m;k++){
  const double* n=d+3*k;double cap=n[1]<0?-2.2/n[1]:1e8;
  std::vector<double> hits;
  for(int j=0;j<nf;j++){
   auto a=tri+9*j,b=a+3,c=a+6;
   double e[3],f[3],p[3],q[3];for(int l=0;l<3;l++){e[l]=b[l]-a[l];f[l]=c[l]-a[l];}
   for(int l=0;l<3;l++){int i=(l+1)%3,h=(l+2)%3;p[l]=n[i]*f[h]-n[h]*f[i];q[l]=-a[i]*e[h]+a[h]*e[i];}
   double det=e[0]*p[0]+e[1]*p[1]+e[2]*p[2];if(fabs(det)<1e-12)continue;
   double u=-(a[0]*p[0]+a[1]*p[1]+a[2]*p[2])/det;if(u< -1e-8||u>1+1e-8)continue;
   double v=(n[0]*q[0]+n[1]*q[1]+n[2]*q[2])/det;if(v< -1e-8||u+v>1+1e-8)continue;
   double t=(f[0]*q[0]+f[1]*q[1]+f[2]*q[2])/det;if(t>0&&t<cap-1e-8)hits.push_back(t);
  }
  std::sort(hits.begin(),hits.end());hits.erase(std::unique(hits.begin(),hits.end(),[](double a,double b){return fabs(a-b)<1e-7;}),hits.end());
  if(cap<1e7&&hits.size()%2==0)hits.push_back(cap);out[k]=hits.empty()?NAN:hits.back();
 }
}
