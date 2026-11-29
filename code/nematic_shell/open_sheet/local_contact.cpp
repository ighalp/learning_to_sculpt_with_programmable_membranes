#include "energy.cpp"
#include <algorithm>
#include <numeric>
static bool segment(V p,V q,V a,V b,V c){
 V d=sub(q,p),e=sub(b,a),g=sub(c,a),h=cross(d,g);double den=dot(e,h);
 if(std::abs(den)<1e-15)return false;
 V w=sub(p,a);double u=dot(w,h)/den;if(u<=1e-8 || u>=1-1e-8)return false;
 V t=cross(w,e);double v=dot(d,t)/den,s=dot(g,t)/den;return v>1e-8 && u+v<1-1e-8 && s>1e-8 && s<1-1e-8;
}
extern "C" int contact_marks(int n,const V*x,const int*f,int*marks){
 std::vector<int> idx(n);std::iota(idx.begin(),idx.end(),0);
 std::vector<V>lo(n),hi(n);for(int i=0;i<n;i++)for(int k=0;k<3;k++){
 lo[i][k]=std::min({x[f[3*i]][k],x[f[3*i+1]][k],x[f[3*i+2]][k]});
 hi[i][k]=std::max({x[f[3*i]][k],x[f[3*i+1]][k],x[f[3*i+2]][k]});}
 std::sort(idx.begin(),idx.end(),[&](int a,int b){return lo[a][0]<lo[b][0];});
 int count=0;
 for(int a=0;a<n;a++)for(int b=a+1;b<n;b++){int i=idx[a],j=idx[b];
 if(lo[j][0]>hi[i][0])break;
 if(lo[i][1]>hi[j][1]||lo[j][1]>hi[i][1]||lo[i][2]>hi[j][2]||lo[j][2]>hi[i][2])continue;
 const int* u=f+3*i;const int*v=f+3*j;bool shared=false,hit=false;
 for(int k=0;k<3;k++)for(int l=0;l<3;l++)if(u[k]==v[l])shared=true;
 if(shared)continue;
 for(int k=0;k<3&&!hit;k++)hit=segment(x[u[k]],x[u[(k+1)%3]],x[v[0]],x[v[1]],x[v[2]])||segment(x[v[k]],x[v[(k+1)%3]],x[u[0]],x[u[1]],x[u[2]]);
 count+=hit;if(hit && marks){for(int k=0;k<3;k++){marks[u[k]]=1;marks[v[k]]=1;}}
 }return count;
}

extern "C" int contacts(int n,const V*x,const int*f){return contact_marks(n,x,f,nullptr);}
