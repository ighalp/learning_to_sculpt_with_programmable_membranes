#include <cmath>
#include <vector>
#include <array>
using V=std::array<double,3>;
static V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
static V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
static double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
extern "C" double energy(int n,int m,const V*x,const int*f,const double*C,const double*fe,double field,double A0,double gas){
 std::vector<V>B(n),S(n);std::vector<double>A(n);double area=0,vol=0;
 for(int k=0;k<m;k++){
  const int *idx=f+3*k;V a=x[idx[0]],b=x[idx[1]],c=x[idx[2]],t=cross(sub(b,a),sub(c,a));double l=std::sqrt(dot(t,t));if(l<1e-12)return INFINITY;
  area+=.5*l;vol+=dot(a,cross(b,c))/6;
  for(int j=0;j<3;j++){
   int i=idx[j];V q=cross(sub(x[idx[(j+1)%3]],x[idx[(j+2)%3]]),t);A[i]+=l/6;
   for(int d=0;d<3;d++){S[i][d]+=t[d];B[i][d]+=.5*q[d]/l;}
  }
 }
 if(vol<=0)return INFINITY;
 double E=2*(area-A0)*(area-A0)/A0-gas*std::log(vol)+.005*vol;
 for(int i=0;i<n;i++){double h=dot(B[i],S[i])/(std::sqrt(dot(S[i],S[i]))*A[i]);E+=.5*A[i]*(h-C[i])*(h-C[i])-field*fe[i]*B[i][2];}
 return E;
}
