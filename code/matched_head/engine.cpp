#include <queue>
// C++17 numerical engine. No third-party dependencies; double precision throughout.
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <random>
#include <stdexcept>
#include <string>
#include <memory>
#include <future>
#include <thread>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <iomanip>
namespace {
using V=std::array<double,3>;using M=std::array<double,9>;using F=std::array<int,3>;
// Pair sums are split into a fixed number of blocks reduced in order, so results do not depend on core count.
// Default 4 reproduces the summation order, and hence archived trajectories, of the previous engine bit for bit; FBP_PAIR_BLOCKS=16 is faster on many cores but follows a different round-off path.
// Tether-and-bead constraints of Gompper and Kroll (2004), Sec. 2.2, as smooth walls (Noguchi-Gompper style):
// bonded vertices keep tetherMin <= l <= tetherMax, non-bonded vertices keep r >= beadMin. Zero energy inside the
// allowed range. tetherK = 0 disables them (original model).
static double tetherMin=0,tetherMax=0,tetherK=0,beadMin=0;
static int pairBlocks(){static int b=[]{const char*e=std::getenv("FBP_PAIR_BLOCKS");int v=e?std::atoi(e):4;return v<1?4:std::min(v,64);}();return b;}

using std::vector;constexpr double PI=3.14159265358979323846;
V add(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};} V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};} V mul(V a,double s){return {a[0]*s,a[1]*s,a[2]*s};}double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}double norm(V a){return sqrt(dot(a,a));}V unit(V a){double n=norm(a);if(n<1e-15)throw std::runtime_error("Zero vector");return mul(a,1/n);}void acc(V &a,V b,double s=1){for(int k=0;k<3;k++)a[k]+=s*b[k];}V mv(M a,V b){return {a[0]*b[0]+a[1]*b[1]+a[2]*b[2],a[3]*b[0]+a[4]*b[1]+a[5]*b[2],a[6]*b[0]+a[7]*b[1]+a[8]*b[2]};}M tr(M a){return {a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]};}M mm(M a,M b){M c{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)c[3*i+j]+=a[3*i+k]*b[3*k+j];return c;}
M inv(M a,double *det=nullptr){M c={a[4]*a[8]-a[5]*a[7],a[2]*a[7]-a[1]*a[8],a[1]*a[5]-a[2]*a[4],a[5]*a[6]-a[3]*a[8],a[0]*a[8]-a[2]*a[6],a[2]*a[3]-a[0]*a[5],a[3]*a[7]-a[4]*a[6],a[1]*a[6]-a[0]*a[7],a[0]*a[4]-a[1]*a[3]};double d=a[0]*c[0]+a[1]*c[3]+a[2]*c[6];if(std::abs(d)<1e-18)throw std::runtime_error("Singular metric");if(det)*det=d;for(auto &x:c)x/=d;return c;}
M chol(M a){M L{};for(int i=0;i<3;i++)for(int j=0;j<=i;j++){double s=a[3*i+j];for(int k=0;k<j;k++)s-=L[3*i+k]*L[3*j+k];if(i==j){if(s<=1e-16)throw std::runtime_error("Singular mobility");L[3*i+j]=sqrt(s);}else L[3*i+j]=s/L[3*j+j];}return L;}
struct Params{double k,s,g,p,b,ms,gamma,dt,T,kappa,eps,eta,flip;int bendingModel=0;};
struct Loc{int face;V lam;M J{};};struct Edge{int a,b;vector<int> faces;};struct Node{V u;vector<int> ids;vector<double>w;Loc loc;};
struct Mesh{vector<V> R;vector<F> f,fe;vector<Edge> edges;vector<M> ri;vector<Node> nodes;vector<std::array<int,2>> ge;vector<vector<std::array<int,2>>>adj;int portals;
 // Accelerate material-chart lookup. Every returned face passes the same
 // barycentric inclusion test as the full scan; a miss falls back to it.
 std::unordered_map<int,vector<int>> buckets;
 static int key(V x){int v[3];for(int i=0;i<3;i++)v[i]=int(floor((x[i]+1.2)*8));return v[0]*1024+v[1]*32+v[2];}
 Loc locate(V u)const{auto it=buckets.find(key(u));if(it!=buckets.end())for(int k:it->second){V w=mv(ri[k],u);double sum=w[0]+w[1]+w[2];if(sum>0){V b=mul(w,1/sum);if(*std::min_element(b.begin(),b.end())>1e-12)return {k,b,{}};}}
 Loc best{};double score=-1e99;for(int k=0;k<(int)f.size();k++){V raw=mv(ri[k],u);double sm=raw[0]+raw[1]+raw[2];if(sm<=0)continue;V lam=mul(raw,1/sm);double lo=*std::min_element(lam.begin(),lam.end());if(lo>score){best.face=k;best.lam=lam;score=lo;}if(lo>=-1e-12)break;}if(score<-.00001)throw std::runtime_error("Reference chart failure");return best;}
 Mesh(vector<V> r,vector<F> faces,int pp):R(r),f(faces),portals(pp){std::map<std::pair<int,int>,int> em;for(int k=0;k<(int)f.size();k++){auto &t=f[k];if(dot(cross(sub(R[t[1]],R[t[0]]),sub(R[t[2]],R[t[0]])),R[t[0]])<0)std::swap(t[1],t[2]);M c{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)c[3*i+j]=R[t[j]][i];ri.push_back(inv(c));V ctr=unit(add(add(R[t[0]],R[t[1]]),R[t[2]]));buckets[key(ctr)].push_back(k);F ids;for(int j=0;j<3;j++){int a=std::min(t[j],t[(j+1)%3]),b=std::max(t[j],t[(j+1)%3]);auto key=std::make_pair(a,b);if(!em.count(key)){em[key]=edges.size();edges.push_back({a,b,{}});}int e=em[key];edges[e].faces.push_back(k);ids[j]=e;}fe.push_back(ids);}if((int)R.size()-(int)edges.size()+(int)f.size()!=2)throw std::runtime_error("Not spherical topology");for(auto e:edges)if(e.faces.size()!=2)throw std::runtime_error("Open mesh");for(int i=0;i<(int)R.size();i++)nodes.push_back({R[i],{i},{1},{}});vector<vector<int>> en;for(auto e:edges){vector<int> ns={e.a,e.b};for(int j=1;j<portals;j++){double w=double(j)/portals;ns.push_back(nodes.size());nodes.push_back({unit(add(mul(R[e.a],1-w),mul(R[e.b],w))),{e.a,e.b},{1-w,w},{}});}en.push_back(ns);}std::set<std::pair<int,int>> seen;for(auto es:fe){vector<int> ns;for(int e:es)for(int n:en[e])if(std::find(ns.begin(),ns.end(),n)==ns.end())ns.push_back(n);for(int i=0;i<(int)ns.size();i++)for(int j=i+1;j<(int)ns.size();j++){int a=std::min(ns[i],ns[j]),b=std::max(ns[i],ns[j]);if(seen.insert({a,b}).second)ge.push_back({a,b});}}adj.resize(nodes.size());for(int k=0;k<(int)ge.size();k++){auto e=ge[k];adj[e[0]].push_back({e[1],k});adj[e[1]].push_back({e[0],k});}if(portals==1){std::vector<char> seenVertex(R.size(),0);for(int fi=0;fi<(int)f.size();fi++)for(int j=0;j<3;j++){int vi=f[fi][j];if(!seenVertex[vi]){seenVertex[vi]=1;nodes[vi].loc.face=fi;nodes[vi].loc.lam={0,0,0};nodes[vi].loc.lam[j]=1.;}}}else{for(auto &n:nodes)n.loc=locate(n.u);}}
};
V point(const vector<V>&X,const vector<int>&ids,const vector<double>&w){V p{};for(int k=0;k<(int)ids.size();k++)acc(p,X[ids[k]],w[k]);return p;}
V point(const vector<V>&X,F ids,V w){V p{};for(int k=0;k<3;k++)acc(p,X[ids[k]],w[k]);return p;}
struct Chart{Loc loc;M J,H,Q;double logj;V x;};
Chart chart(V u,const Mesh&m,const vector<V>&X,Loc l){auto f=m.f[l.face];M ri=m.ri[l.face],J{};V raw=mv(ri,u);double sm=raw[0]+raw[1]+raw[2];for(int k=0;k<3;k++)for(int d=0;d<3;d++){double der=(ri[3*k+d]*sm-raw[k]*(ri[d]+ri[3+d]+ri[6+d]))/(sm*sm);for(int a=0;a<3;a++)J[3*a+d]+=X[f[k]][a]*der;}V e1=unit(cross(u,std::abs(u[2])>.9?V{1,0,0}:V{0,0,1})),e2=cross(u,e1),j1=mv(J,e1),j2=mv(J,e2);double aa=dot(j1,j1),bb=dot(j1,j2),cc=dot(j2,j2),det=aa*cc-bb*bb;if(det<=1e-14)throw std::runtime_error("Particle metric");M H{};for(int a=0;a<3;a++)for(int b=0;b<3;b++)H[3*a+b]=(cc*e1[a]*e1[b]-bb*(e1[a]*e2[b]+e2[a]*e1[b])+aa*e2[a]*e2[b])/det;V x{};for(int k=0;k<3;k++)acc(x,X[f[k]],l.lam[k]);l.J=J;return {l,J,H,mm(H,tr(J)),.5*log(det),x};}
// Local forward automatic differentiation of l_e * theta_e. The stencil has
// four vertices (12 Cartesian coordinates), so no global AD library is needed.
struct Dual {
 double v=0;std::array<double,12>d{};Dual(double value=0):v(value){}
 static Dual variable(double v,int k){Dual x(v);x.d[k]=1;return x;}
};
Dual operator+(Dual a,const Dual&b){a.v+=b.v;for(int k=0;k<12;k++)a.d[k]+=b.d[k];return a;}
Dual operator-(Dual a,const Dual&b){a.v-=b.v;for(int k=0;k<12;k++)a.d[k]-=b.d[k];return a;}
Dual operator*(const Dual&a,const Dual&b){Dual c(a.v*b.v);for(int k=0;k<12;k++)c.d[k]=a.d[k]*b.v+a.v*b.d[k];return c;}
Dual operator/(const Dual&a,const Dual&b){Dual c(a.v/b.v);for(int k=0;k<12;k++)c.d[k]=(a.d[k]-c.v*b.d[k])/b.v;return c;}
Dual dsqrt(const Dual&a){Dual c(sqrt(a.v));for(int k=0;k<12;k++)c.d[k]=a.d[k]/(2*c.v);return c;}
Dual datan2(const Dual&y,const Dual&x){Dual c(atan2(y.v,x.v));double den=x.v*x.v+y.v*y.v;for(int k=0;k<12;k++)c.d[k]=(x.v*y.d[k]-y.v*x.d[k])/den;return c;}
using DV=std::array<Dual,3>;
DV dsub(DV a,DV b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
DV dcross(DV a,DV b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
Dual ddot(DV a,DV b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
DV dunit(DV a){auto n=dsqrt(ddot(a,a));return {a[0]/n,a[1]/n,a[2]/n};}
// Independent signed-curvature coupling at fixed area coefficient.
static double spontaneousCurvature = 0.0;
extern "C" void set_spontaneous_curvature(double value){spontaneousCurvature=value;}
struct BendResult{double energy=0;vector<V>grad;};
BendResult steinerBending(const vector<V>&X,const Mesh&m,double kappa){
 int nv=X.size();vector<double>A(nv),H(nv);BendResult out;out.grad.resize(nv);if(kappa==0)return out;
 for(auto f:m.f){double area=norm(cross(sub(X[f[1]],X[f[0]]),sub(X[f[2]],X[f[0]])))/2;for(int i:f)A[i]+=area/3;}
 struct EdgeDerivative{std::array<int,4>ids;Dual curvature;};vector<EdgeDerivative>terms;terms.reserve(m.edges.size());
 for(auto e:m.edges){
  auto f=m.f[e.faces[0]],g=m.f[e.faces[1]];int a=-1,b=-1,c=-1,d=-1;
  for(int k=0;k<3;k++)if((f[k]==e.a&&f[(k+1)%3]==e.b)||(f[k]==e.b&&f[(k+1)%3]==e.a)){a=f[k];b=f[(k+1)%3];c=f[(k+2)%3];}
  for(int i:g)if(i!=a&&i!=b)d=i;std::array<int,4>ids{a,b,c,d};std::array<DV,4>x;
  for(int j=0;j<4;j++)for(int k=0;k<3;k++)x[j][k]=Dual::variable(X[ids[j]][k],3*j+k);
  DV edge=dsub(x[1],x[0]),axis=dunit(edge),n1=dunit(dcross(edge,dsub(x[2],x[0]))),n2=dunit(dcross(dsub(x[0],x[1]),dsub(x[3],x[1])));
  Dual theta=datan2(ddot(axis,dcross(n1,n2)),ddot(n1,n2)),lt=dsqrt(ddot(edge,edge))*theta;
  H[a]+=lt.v/4;H[b]+=lt.v/4;terms.push_back({ids,lt});
 }
 vector<double>gH(nv),gA(nv);for(int i=0;i<nv;i++){out.energy+=2*kappa*H[i]*H[i]/A[i];out.energy-=2*kappa*spontaneousCurvature*H[i];gH[i]=4*kappa*H[i]/A[i]-2*kappa*spontaneousCurvature;gA[i]=-2*kappa*H[i]*H[i]/(A[i]*A[i]);}
 for(auto term:terms){double factor=(gH[term.ids[0]]+gH[term.ids[1]])/4;for(int j=0;j<4;j++)for(int k=0;k<3;k++)out.grad[term.ids[j]][k]+=factor*term.curvature.d[3*j+k];}
 for(auto f:m.f){V n=unit(cross(sub(X[f[1]],X[f[0]]),sub(X[f[2]],X[f[0]])));double factor=(gA[f[0]]+gA[f[1]]+gA[f[2]])/6;for(int k=0;k<3;k++)acc(out.grad[f[k]],cross(sub(X[f[(k+1)%3]],X[f[(k+2)%3]]),n),factor);}
 return out;
}
struct Geo{double tether=0,area=0,volume=0,energy=0,bend=0,quality=1,meanEdge=0,logw=0,logK=0;vector<V> grad,normals;vector<M>K,Ki,L;};
Geo geometryCore(const vector<V>&X,const Mesh&m,Params p){
 if(p.bendingModel==1){Params base=p;base.bendingModel=0;base.kappa=0;Geo result=geometryCore(X,m,base);BendResult bending=steinerBending(X,m,p.kappa);result.bend=bending.energy;result.energy+=bending.energy-8*PI*p.kappa;for(int i=0;i<(int)X.size();i++)acc(result.grad[i],bending.grad[i]);return result;}
 int nv=X.size(),ne=m.edges.size();Geo out;vector<double>A(nv),C(ne),ta,ga(nv);vector<V>L(nv),normal(nv),tn,tc,gl(nv);vector<M>G(nv);for(int k=0;k<(int)m.f.size();k++){auto f=m.f[k];V ab=sub(X[f[1]],X[f[0]]),ac=sub(X[f[2]],X[f[0]]),cr=cross(ab,ac);double sn=norm(cr);if(sn<=1e-12)throw std::runtime_error("Collapsed face");double ar=sn/2;V n=mul(cr,1/sn),cot{};out.area+=ar;out.volume+=dot(X[f[0]],cross(X[f[1]],X[f[2]]))/6;double lens=dot(ab,ab)+dot(ac,ac)+dot(sub(X[f[2]],X[f[1]]),sub(X[f[2]],X[f[1]]));out.quality=std::min(out.quality,4*sqrt(3.)*ar/lens);for(int j=0;j<3;j++){int i=f[j];cot[j]=dot(sub(X[f[(j+1)%3]],X[i]),sub(X[f[(j+2)%3]],X[i]))/sn;C[m.fe[k][(j+1)%3]]+=cot[j];A[i]+=ar/3;acc(normal[i],cr);for(int a=0;a<3;a++)for(int b=0;b<3;b++)G[i][3*a+b]+=ar/3*n[a]*n[b];}ta.push_back(ar);tn.push_back(n);tc.push_back(cot);}for(int k=0;k<ne;k++){auto e=m.edges[k];V d=sub(X[e.a],X[e.b]);out.meanEdge+=norm(d);acc(L[e.a],d,C[k]);acc(L[e.b],d,-C[k]);if(dot(tn[e.faces[0]],tn[e.faces[1]])<-.9)throw std::runtime_error("Unresolved fold");}out.meanEdge/=ne;if(out.quality<.12||out.volume<=0)throw std::runtime_error("Mesh quality/volume");for(int i=0;i<nv;i++){double ll=dot(L[i],L[i]);out.bend+=p.kappa*ll/(8*A[i]);gl[i]=mul(L[i],p.kappa/(4*A[i]));ga[i]=-p.kappa*ll/(8*A[i]*A[i]);normal[i]=unit(normal[i]);}
 double ar=out.area/(4*PI),vr=out.volume/(4*PI/3),z=p.gamma-1,gas=std::abs(z)<1e-8?-p.g*log(vr):p.g*expm1(-z*log(vr))/z;out.energy=.5*p.k*(ar-1)*(ar-1)+p.s*(ar-1)+gas+p.p*(vr-1)+.5*p.b*(vr-1)*(vr-1)+out.bend-8*PI*p.kappa;out.grad.resize(nv);double da=(p.k*(ar-1)+p.s)/(4*PI),dv=(-p.g*pow(vr,-p.gamma)+p.p+p.b*(vr-1))/(4*PI/3);vector<double>dc(ne);for(int k=0;k<ne;k++){auto e=m.edges[k];V d=sub(X[e.a],X[e.b]),g=sub(gl[e.a],gl[e.b]);acc(out.grad[e.a],g,C[k]);acc(out.grad[e.b],g,-C[k]);dc[k]=dot(g,d);}for(int k=0;k<(int)m.f.size();k++){auto f=m.f[k];V n=tn[k];double coefA=da+(ga[f[0]]+ga[f[1]]+ga[f[2]])/3;for(int j=0;j<3;j++){int i=f[j],b=f[(j+1)%3],c=f[(j+2)%3];acc(out.grad[i],cross(sub(X[b],X[c]),n),coefA/2);acc(out.grad[i],cross(X[b],X[c]),dv/6);V a=sub(X[b],X[i]),v=sub(X[c],X[i]);double sn=2*ta[k],ct=tc[k][j],coef=dc[m.fe[k][(j+1)%3]];V d1=mul(sub(v,mul(cross(v,n),ct)),1/sn),d2=mul(sub(a,mul(cross(n,a),ct)),1/sn);acc(out.grad[b],d1,coef);acc(out.grad[c],d2,coef);acc(out.grad[i],add(d1,d2),-coef);}}out.normals=tn;return out;}
// Wall energy U = (tetherK/2) (excess/tetherMin)^2 on bonds outside [tetherMin,tetherMax] and on non-bonded
// vertex pairs closer than beadMin (hashed grid, cell = beadMin). Gradient is accumulated into grad.
double tetherEnergy(const vector<V>&X,const Mesh&m,vector<V>&grad){
 if(tetherK<=0)return 0;double E=0,s2=tetherMin*tetherMin;
 for(const auto&e:m.edges){V d=sub(X[e.a],X[e.b]);double l=norm(d),x=0;if(l>tetherMax)x=l-tetherMax;else if(l<tetherMin)x=l-tetherMin;if(x==0||l<=0)continue;
  E+=.5*tetherK*x*x/s2;V g=mul(d,tetherK*x/s2/l);acc(grad[e.a],g);acc(grad[e.b],mul(g,-1));}
 if(beadMin>0){int nv=X.size();std::unordered_map<long long,vector<int>>cells;auto key=[](long long x,long long y,long long z){return (x*73856093LL)^(y*19349663LL)^(z*83492791LL);};
  auto ci=[&](double v){return (long long)std::floor(v/beadMin);};
  for(int i=0;i<nv;i++)cells[key(ci(X[i][0]),ci(X[i][1]),ci(X[i][2]))].push_back(i);
  std::unordered_set<long long>bonded;for(const auto&e:m.edges)bonded.insert((long long)std::min(e.a,e.b)*nv+std::max(e.a,e.b));
  double b2=beadMin*beadMin;std::unordered_set<long long>seen;
  for(int i=0;i<nv;i++){long long cx=ci(X[i][0]),cy=ci(X[i][1]),cz=ci(X[i][2]);
   for(long long dx=-1;dx<=1;dx++)for(long long dy=-1;dy<=1;dy++)for(long long dz=-1;dz<=1;dz++){auto it=cells.find(key(cx+dx,cy+dy,cz+dz));if(it==cells.end())continue;
    for(int j:it->second){if(j<=i)continue;V d=sub(X[i],X[j]);double r2=dot(d,d);if(r2>=b2)continue;long long pk=(long long)i*nv+j;
     if(bonded.count(pk)||!seen.insert(pk).second)continue;   // hash collisions may visit a pair twice
     double r=sqrt(r2),x=r-beadMin;E+=.5*tetherK*x*x/s2;if(r>0){V g=mul(d,tetherK*x/s2/r);acc(grad[i],g);acc(grad[j],mul(g,-1));}}}}}
 return E;}
#include "memory.inc"
Geo geometry(const vector<V>&X,const Mesh&m,Params p){Geo g=geometryCore(X,m,p);if(tetherK>0){double e=tetherEnergy(X,m,g.grad);g.tether=e;g.energy+=e;}
 if(faceWeight>0){vector<V>centers(m.f.size()),grad(m.f.size());
 for(size_t i=0;i<m.f.size();i++){auto t=m.f[i];centers[i]=mul(add(add(X[t[0]],X[t[1]]),X[t[2]]),1./3);}
 g.energy+=faceMemory.evaluate(centers,grad,faceWeight);
 for(size_t i=0;i<m.f.size();i++)for(int v:m.f[i])acc(g.grad[v],grad[i],1./3);}
 return g;}
struct Pt{F ids;V w;double angle;V x{},g{},tu{},tv{};bool crossing=false;};struct Arc{double length=0;V gu{},gv{};vector<Pt>pts;};
Arc arc(V u,V v,Loc lu,Loc lv,const Mesh&m,const vector<V>&X,bool gradient){double c=std::clamp(dot(u,v),-1.,1.);V cr=cross(u,v);double sn=norm(cr),angle=atan2(sn,c);Arc out;if(angle<1e-10)return out;if(sn<1e-8){V axis{1,0,0};if(std::abs(u[1])<std::abs(dot(axis,u)))axis={0,1,0};if(std::abs(u[2])<std::abs(dot(axis,u)))axis={0,0,1};Loc l=chart(axis,m,X,m.locate(axis)).loc;Arc a=arc(u,axis,lu,l,m,X,gradient),b=arc(axis,v,l,lv,m,X,gradient);a.length+=b.length;a.gv=b.gv;a.pts.insert(a.pts.end(),b.pts.begin(),b.pts.end());return a;}auto f=m.f[lu.face],h=m.f[lv.face];out.pts.reserve(16);out.pts.push_back({{f[0],f[1],f[2]},{lu.lam[0],lu.lam[1],lu.lam[2]},0});out.pts.push_back({{h[0],h[1],h[2]},{lv.lam[0],lv.lam[1],lv.lam[2]},angle});V kh=mul(cr,1/sn);if(lu.face!=lv.face){
 auto crossing=[&](int ei,double after,Pt &pt){const auto &e=m.edges[ei];V a=m.R[e.a],ab=sub(m.R[e.b],a);double den=dot(cr,ab);if(std::abs(den)<1e-14)return false;double na=dot(cr,a),t=-na/den;if(t<=1e-11||t>=1-1e-11)return false;V ref=add(a,mul(ab,t));double ang=atan2(dot(kh,cross(u,ref)),dot(u,ref));if(ang<=after+1e-10||ang>=angle-1e-10)return false;pt=Pt{{e.a,e.b},{1-t,t},ang};if(gradient){V dn=mul(add(mul(a,-den),mul(ab,na)),1/(den*den));pt.tu=cross(v,dn);pt.tv=cross(dn,u);pt.crossing=true;}return true;};
 int face=lu.face;double after=0;bool complete=false;for(int step=0;step<(int)m.f.size();step++){if(face==lv.face){complete=true;break;}int best=-1;Pt next;double ang=INFINITY;for(int ei:m.fe[face]){Pt pt;if(crossing(ei,after,pt)&&pt.angle<ang){ang=pt.angle;next=pt;best=ei;}}if(best<0)break;out.pts.push_back(next);after=ang;const auto &e=m.edges[best];face=e.faces[0]==face?e.faces[1]:e.faces[0];}
 if(!complete){out.pts.resize(2);for(int ei=0;ei<(int)m.edges.size();ei++){Pt pt;if(crossing(ei,0,pt))out.pts.push_back(pt);}}
 }std::sort(out.pts.begin(),out.pts.end(),[](const Pt&a,const Pt&b){return a.angle<b.angle;});for(auto &p:out.pts)p.x=point(X,p.ids,p.w);for(int k=1;k<(int)out.pts.size();k++){V dx=sub(out.pts[k].x,out.pts[k-1].x);double d=norm(dx);out.length+=d;if(gradient&&d>1e-12){acc(out.pts[k].g,dx,1/d);acc(out.pts[k-1].g,dx,-1/d);}}if(gradient){out.gu=mv(tr(lu.J),out.pts.front().g);out.gv=mv(tr(lv.J),out.pts.back().g);for(const auto &p:out.pts)if(p.crossing){double factor=dot(p.g,sub(X[p.ids[1]],X[p.ids[0]]));acc(out.gu,p.tu,factor);acc(out.gv,p.tv,factor);}}return out;}
void arcgrad(vector<V>&gx,const Arc&a,double weight){for(const auto &p:a.pts)for(int k=0;k<(int)p.ids.size();k++)acc(gx[p.ids[k]],p.g,weight*p.w[k]);}
static int pairLaw=0; // 0 original, 1 squared intrinsic, 2 squared physical chord
extern "C" void set_pair_law(int value){pairLaw=value;}
struct Pair{double energy=0;vector<V>gu,gx;vector<double>per;};
#include "graph.inc"
Pair pairs(const vector<V>&X,const vector<V>&u,const Mesh&m,const vector<double>&W,double eps,const vector<Chart>&ch){int N=u.size(),P=m.nodes.size();
 if(pairLaw==4 || pairLaw==5){
  auto out=edge_graph_pairs(X,m,W,ch,pairLaw==5);
  if(particleWeight>0){
   vector<V>positions(N),grad(N);for(int i=0;i<N;i++)positions[i]=ch[i].x;
   out.energy+=particleMemory.evaluate(positions,grad,particleWeight);
   for(int i=0;i<N;i++){acc(out.gu[i],mv(tr(ch[i].J),grad[i]));
    auto loc=ch[i].loc;for(int k=0;k<3;k++)acc(out.gx[m.f[loc.face][k]],grad[i],loc.lam[k]);}
  }return out;}
 if(pairLaw==2 || pairLaw==3){
  Pair out;out.gu.resize(N);out.gx.resize(X.size());out.per.resize(N);vector<V> gp(N);
  for(int i=0;i<N;i++)for(int j=0;j<i;j++){V d=sub(ch[i].x,ch[j].x);double w=W[i*N+j],r=norm(d),en=pairLaw==3?w*r:w*dot(d,d);double slope=pairLaw==3?(r>1e-12?w/r:0):2*w;out.energy+=en;out.per[i]+=.5*en;out.per[j]+=.5*en;acc(gp[i],d,slope);acc(gp[j],d,-slope);}
  for(int i=0;i<N;i++){out.gu[i]=mv(tr(ch[i].J),gp[i]);auto l=ch[i].loc;for(int a=0;a<3;a++)acc(out.gx[m.f[l.face][a]],gp[i],l.lam[a]);}
  return out;
 }
if(std::all_of(W.begin(),W.end(),[](double w){return w==0;})){Pair out;out.gu.resize(N);out.gx.resize(X.size());out.per.resize(N);return out;}vector<Loc>nl;vector<V>nx;for(const auto &n:m.nodes){nl.push_back(chart(n.u,m,X,n.loc).loc);nx.push_back(point(X,n.ids,n.w));}vector<double>length;for(auto e:m.ge)length.push_back(norm(sub(nx[e[0]],nx[e[1]])));vector<vector<double>>conn(N,vector<double>(P)),dist;vector<vector<int>>prevs,eds,roots;dist.resize(N);prevs.resize(N);eds.resize(N);roots.resize(N);
 auto particlePaths=[&](int begin,int end){for(int i=begin;i<end;i++){
  for(int k=0;k<P;k++)conn[i][k]=arc(u[i],m.nodes[k].u,ch[i].loc,nl[k],m,X,false).length;
  auto d=conn[i];vector<int>prev(P,-1),ed(P,-1),root(P),used(P);for(int k=0;k<P;k++)root[k]=k;
  for(int step=0;step<P;step++){int best=-1;double val=INFINITY;for(int k=0;k<P;k++)if(!used[k]&&d[k]<val){val=d[k];best=k;}if(best<0)break;used[best]=1;for(auto link:m.adj[best]){double nd=val+length[link[1]];if(nd<d[link[0]]-1e-12){d[link[0]]=nd;prev[link[0]]=best;ed[link[0]]=link[1];root[link[0]]=root[best];}}}
  dist[i]=std::move(d);prevs[i]=std::move(prev);eds[i]=std::move(ed);roots[i]=std::move(root);
 }};
 int pathThreads=N>=160?pairBlocks():1;
 if(pathThreads==1)particlePaths(0,N);else{vector<std::future<void>>jobs;for(int t=0;t<pathThreads;t++)jobs.push_back(std::async(std::launch::async,particlePaths,N*t/pathThreads,N*(t+1)/pathThreads));for(auto &job:jobs)job.get();}
 auto compute=[&](int begin,int end){Pair out;out.gu.resize(N);out.gx.resize(X.size());out.per.resize(N);vector<vector<double>>cw(N,vector<double>(P));vector<double>ew(length.size());for(int i=begin;i<end;i++)for(int j=i+1;j<N;j++){Arc direct=arc(u[i],u[j],ch[i].loc,ch[j].loc,m,X,true);double distance=direct.length;int node=-1;if(ch[i].loc.face!=ch[j].loc.face)for(int k=0;k<P;k++){double candidate=dist[i][k]+conn[j][k];if(candidate<distance-1e-11){distance=candidate;node=k;}}double r=sqrt(distance*distance+eps*eps),en=W[i*N+j]*(r-eps),force=r>0?W[i*N+j]*distance/r:0;if(pairLaw==1){en=W[i*N+j]*distance*distance;force=2*W[i*N+j]*distance;}out.energy+=en;out.per[i]+=.5*en;out.per[j]+=.5*en;if(node<0){acc(out.gu[i],direct.gu,force);acc(out.gu[j],direct.gv,force);arcgrad(out.gx,direct,force);}else{cw[i][roots[i][node]]+=force;cw[j][node]+=force;int at=node;while(prevs[i][at]>=0){ew[eds[i][at]]+=force;at=prevs[i][at];}}}for(int i=0;i<N;i++)for(int k=0;k<P;k++)if(std::abs(cw[i][k])>1e-15){Arc a=arc(u[i],m.nodes[k].u,ch[i].loc,nl[k],m,X,true);acc(out.gu[i],a.gu,cw[i][k]);arcgrad(out.gx,a,cw[i][k]);}for(int k=0;k<(int)ew.size();k++)if(std::abs(ew[k])>1e-15&&length[k]>1e-12){auto e=m.ge[k];V d=mul(sub(nx[e[0]],nx[e[1]]),ew[k]/length[k]);for(int j=0;j<2;j++){auto n=m.nodes[e[j]];for(int v=0;v<(int)n.ids.size();v++)acc(out.gx[n.ids[v]],d,(j==0?1:-1)*n.w[v]);}}return out;};int threads=N>=160?pairBlocks():1;if(threads==1)return compute(0,N);vector<std::future<Pair>>jobs;for(int t=0;t<threads;t++){int begin=int(N*(1-sqrt(1-double(t)/threads))),end=t==threads-1?N:int(N*(1-sqrt(1-double(t+1)/threads)));jobs.push_back(std::async(std::launch::async,compute,begin,end));}Pair out;out.gu.resize(N);out.gx.resize(X.size());out.per.resize(N);for(auto &job:jobs){auto v=job.get();out.energy+=v.energy;for(int i=0;i<N;i++){acc(out.gu[i],v.gu[i]);out.per[i]+=v.per[i];}for(int i=0;i<(int)X.size();i++)acc(out.gx[i],v.gx[i]);}return out;}
double segdist(V a,V b,V c,V d){V u=sub(b,a),v=sub(d,c),w=sub(a,c);double aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ee=dot(v,w),den=aa*cc-bb*bb,s=den>1e-20?(bb*ee-cc*dd)/den:0;s=std::clamp(s,0.,1.);double t=cc>0?(bb*s+ee)/cc:0;if(t<0){t=0;s=std::clamp(-dd/(aa?aa:1),0.,1.);}else if(t>1){t=1;s=std::clamp((bb-dd)/(aa?aa:1),0.,1.);}return norm(sub(add(a,mul(u,s)),add(c,mul(v,t))));}
double ptridist(V p,V a,V b,V c){V ab=sub(b,a),ac=sub(c,a),ap=sub(p,a);double d1=dot(ab,ap),d2=dot(ac,ap);if(d1<=0&&d2<=0)return norm(ap);V bp=sub(p,b);double d3=dot(ab,bp),d4=dot(ac,bp);if(d3>=0&&d4<=d3)return norm(bp);double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return norm(sub(p,add(a,mul(ab,d1/(d1-d3)))));V cp=sub(p,c);double d5=dot(ab,cp),d6=dot(ac,cp);if(d6>=0&&d5<=d6)return norm(cp);double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return norm(sub(p,add(a,mul(ac,d2/(d2-d6)))));double va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0)return norm(sub(p,add(b,mul(sub(c,b),(d4-d3)/(d4-d3+d5-d6)))));return std::abs(dot(ap,unit(cross(ab,ac))));}
bool hits(V a,V b,V p,V q,V r){V d=sub(b,a),e1=sub(q,p),e2=sub(r,p),h=cross(d,e2);double det=dot(e1,h);if(std::abs(det)<1e-12)return false;V s=sub(a,p);double u=dot(s,h)/det;if(u<1e-9||u>1-1e-9)return false;V z=cross(s,e1);double v=dot(d,z)/det,t=dot(e2,z)/det;return v>1e-9&&u+v<1-1e-9&&t>1e-9&&t<1-1e-9;}
double clearanceFull(const vector<V>&X,const Mesh&m){double gap=INFINITY;for(int i=0;i<(int)m.f.size();i++)for(int j=i+1;j<(int)m.f.size();j++){auto a=m.f[i],b=m.f[j];int shared=0;for(int v:a)for(int w:b)shared+=v==w;if(shared>=2)continue;for(int k=0;k<3;k++)if(hits(X[a[k]],X[a[(k+1)%3]],X[b[0]],X[b[1]],X[b[2]])||hits(X[b[k]],X[b[(k+1)%3]],X[a[0]],X[a[1]],X[a[2]]))return 0;if(shared)continue;for(int k=0;k<3;k++){gap=std::min(gap,ptridist(X[a[k]],X[b[0]],X[b[1]],X[b[2]]));gap=std::min(gap,ptridist(X[b[k]],X[a[0]],X[a[1]],X[a[2]]));for(int l=0;l<3;l++)gap=std::min(gap,segdist(X[a[k]],X[a[(k+1)%3]],X[b[l]],X[b[(l+1)%3]]));}}return gap;}
// Same value as clearanceFull: pairs farther apart than one grid cell cannot set the minimum when the
// minimum found among near pairs is below the cell size; otherwise fall back to the full scan.
double clearance(const vector<V>&X,const Mesh&m){
 // Dedicated star-shaped regulator in this experiment. A consistently oriented
 // spherical projection of degree one is single-sheeted. This returns a
 // validity flag; it is not a Euclidean distance for adaptive time stepping.
 double omega=0;
 for(auto f:m.f){V a=X[f[0]],b=X[f[1]],c=X[f[2]];double det=dot(a,cross(b,c));
 if(det<=1e-9)return 0;
 double x=norm(a),y=norm(b),z=norm(c);
 omega+=2*atan2(det,x*y*z+dot(a,b)*z+dot(a,c)*y+dot(b,c)*x);
 }
 return fabs(omega-4*PI)<1e-6 ? 1.:0.;
 int nf=(int)m.f.size();if(nf<200)return clearanceFull(X,m);
 vector<V>lo(nf),hi(nf);double cs=0;V glo{INFINITY,INFINITY,INFINITY},ghi{-INFINITY,-INFINITY,-INFINITY};
 for(int i=0;i<nf;i++){V a=X[m.f[i][0]],b=X[m.f[i][1]],c=X[m.f[i][2]];for(int k=0;k<3;k++){lo[i][k]=std::min({a[k],b[k],c[k]});hi[i][k]=std::max({a[k],b[k],c[k]});cs=std::max(cs,hi[i][k]-lo[i][k]);glo[k]=std::min(glo[k],lo[i][k]);ghi[k]=std::max(ghi[k],hi[i][k]);}}
 cs=std::max(cs,1e-12);int G[3];for(int k=0;k<3;k++)G[k]=std::max(1,std::min(256,int((ghi[k]-glo[k])/cs)+1));
 auto cell=[&](double x,int k){return std::max(0,std::min(G[k]-1,int((x-glo[k])/cs)));};
 std::unordered_map<long long,vector<int>>grid;auto key=[&](int x,int y,int z){return (long long)x*G[1]*G[2]+(long long)y*G[2]+z;};
 for(int i=0;i<nf;i++)for(int x=cell(lo[i][0],0);x<=cell(hi[i][0],0);x++)for(int y=cell(lo[i][1],1);y<=cell(hi[i][1],1);y++)for(int z=cell(lo[i][2],2);z<=cell(hi[i][2],2);z++)grid[key(x,y,z)].push_back(i);
 double gap=INFINITY;vector<int>stamp(nf,-1);
 for(int i=0;i<nf;i++){for(int x=std::max(0,cell(lo[i][0],0)-1);x<=std::min(G[0]-1,cell(hi[i][0],0)+1);x++)for(int y=std::max(0,cell(lo[i][1],1)-1);y<=std::min(G[1]-1,cell(hi[i][1],1)+1);y++)for(int z=std::max(0,cell(lo[i][2],2)-1);z<=std::min(G[2]-1,cell(hi[i][2],2)+1);z++){auto it=grid.find(key(x,y,z));if(it==grid.end())continue;for(int j:it->second){if(j<=i||stamp[j]==i)continue;stamp[j]=i;auto a=m.f[i],b=m.f[j];int shared=0;for(int v:a)for(int w:b)shared+=v==w;if(shared>=2)continue;for(int k=0;k<3;k++)if(hits(X[a[k]],X[a[(k+1)%3]],X[b[0]],X[b[1]],X[b[2]])||hits(X[b[k]],X[b[(k+1)%3]],X[a[0]],X[a[1]],X[a[2]]))return 0;if(shared)continue;for(int k=0;k<3;k++){gap=std::min(gap,ptridist(X[a[k]],X[b[0]],X[b[1]],X[b[2]]));gap=std::min(gap,ptridist(X[b[k]],X[a[0]],X[a[1]],X[a[2]]));for(int l=0;l<3;l++)gap=std::min(gap,segdist(X[a[k]],X[a[(k+1)%3]],X[b[l]],X[b[(l+1)%3]]));}}}}
 if(gap<cs)return gap;return clearanceFull(X,m);}
struct State{vector<V>X,u,gx,gu,drift,rel;vector<Chart>ch;Geo geo;Pair pair;double energy,logw;long long surfaceSteps=0;};
State state(vector<V>X,vector<V>u,const Mesh&m,Params p,const vector<double>&W){State s;s.X=X;s.u=u;s.geo=geometry(X,m,p);for(auto a:u)s.ch.push_back(chart(a,m,X,m.locate(a)));s.pair=pairs(X,u,m,W,p.eps,s.ch);s.gx=s.geo.grad;s.gu=s.pair.gu;for(int i=0;i<(int)X.size();i++)acc(s.gx[i],s.pair.gx[i]);for(int i=0;i<(int)u.size();i++)acc(s.gu[i],u[i],-dot(s.gu[i],u[i]));s.energy=s.geo.energy+s.pair.energy;s.logw=s.geo.logw;for(auto c:s.ch)s.logw+=c.logj;return s;}
struct Noise {vector<V> x,u;vector<vector<V>> sx;};
static double particleMobility=1.;
extern "C" void fbp_particle_mobility(double m){particleMobility=m;}
struct Engine {
 Mesh mesh; Params p; vector<double> W,mu; State s;
 std::mt19937_64 rng; std::normal_distribution<double> normal{0,1};
 double time=0,gap=0,lastAlpha=1,atol=.002,rtol=.02,minSubstep=0,lastErrorNorm=0,radius=1;
 int steps=0,accepted=0,rejected=0,flipTries=0,flipAccepted=0,maxDepth=14;
 long long substeps=0,retries=0; bool sphere=false,adaptive=false;
 vector<V> velocity; std::string lastError,meshStatus="not requested";
 int surfaceSubsteps=0;double surfaceCFL=.2;int meshInterval=10;double meshRelax=.2,meshShift=.03,meshMapTolerance=.005,meshAreaTolerance=.001,meshEnergyTolerance=.002;
 double flipRate=0;std::mt19937_64 flipRng{20261123};long long flipStage1=0,flipInvalid=0,flipErrors=0;std::string lastFlipError;
 long long meshEvents=0,meshBacktracks=0;double meshMaxJump=0,meshSumJump=0,meshVolumeError=0,meshAreaError=0,meshEnergyError=0,meshLastJump=0,meshBefore=1,meshAfter=1;
 Engine(Mesh m,Params pp,vector<V>X,vector<V>u,vector<double>w,unsigned seed):mesh(m),p(pp),W(w),s(state(X,u,mesh,p,W)),rng(seed){
  if(p.flip!=0)throw std::runtime_error("Physical-time solver requires meshFlipRate=0: old flips moved particles artificially");
  if(std::abs(p.eta-1)>1e-12)throw std::runtime_error("Legacy tangential-drag regulator is retired; use eta=1");
  gap=clearance(X,mesh);if(gap<=1e-6)throw std::runtime_error("Intersecting initial mesh");
  vector<double>A(X.size());for(auto f:mesh.f){double ar=norm(cross(sub(X[f[1]],X[f[0]]),sub(X[f[2]],X[f[0]])))/2;for(int i:f)A[i]+=ar/3;}
  for(double a:A)mu.push_back(p.ms/a);velocity.resize(u.size());
 }
 V noise(){return {normal(rng),normal(rng),normal(rng)};}
 vector<V> physical(const State&a)const {vector<V>v;for(int i=0;i<(int)a.u.size();i++)v.push_back(sphere?mul(a.u[i],radius):a.ch[i].x);return v;}
 State evaluate(vector<V>X,vector<V>u){
  if(!sphere)return state(std::move(X),std::move(u),mesh,p,W);
  State a;a.X=std::move(X);a.u=std::move(u);a.geo=s.geo;a.gx.resize(a.X.size());a.gu.resize(a.u.size());a.pair.per.resize(a.u.size());int N=a.u.size();
  for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
   if(W[i*N+j]==0)continue;double d=std::clamp(dot(a.u[i],a.u[j]),-1.,1.),sn=norm(cross(a.u[i],a.u[j])),theta=atan2(sn,d),distance=radius*theta;
   double r=sqrt(distance*distance+p.eps*p.eps),en=W[i*N+j]*(r-p.eps);if(pairLaw==1)en=W[i*N+j]*distance*distance;else if(pairLaw==2)en=2*W[i*N+j]*radius*radius*(1-d);if(pairLaw==3)en=W[i*N+j]*radius*sqrt(2*(1-d));a.pair.energy+=en;a.pair.per[i]+=.5*en;a.pair.per[j]+=.5*en;
   if(sn>1e-8&&theta>1e-8&&r>0){double scale=-W[i*N+j]*distance/r*radius/sn;if(pairLaw==1)scale=-2*W[i*N+j]*distance*radius/sn;else if(pairLaw==2)scale=-2*W[i*N+j]*radius*radius;if(pairLaw==3)scale=-W[i*N+j]*radius/sqrt(2*(1-d));acc(a.gu[i],sub(a.u[j],mul(a.u[i],d)),scale);acc(a.gu[j],sub(a.u[i],mul(a.u[j],d)),scale);}
  }
  a.energy=a.geo.energy+a.pair.energy;a.logw=2*N*log(radius);return a;
 }
 void configure(double aa,double rr,int depth,bool rigid,bool adapt){
  if(!(aa>0)||rr<0||depth<1||depth>24)throw std::runtime_error("Invalid integration tolerances");
  atol=aa;rtol=rr;maxDepth=depth;adaptive=adapt;
  if(rigid){radius=norm(s.X[0]);for(int i=0;i<(int)s.X.size();i++)if(norm(sub(s.X[i],mul(mesh.R[i],radius)))>1e-8)throw std::runtime_error("Analytic sphere requires centered spherical initial vertices");if(p.ms!=0)throw std::runtime_error("Analytic sphere requires zero surface mobility");sphere=true;s=evaluate(s.X,s.u);}
 }
 V bary(V x,F f,const vector<V>&X)const{
  V a=sub(X[f[1]],X[f[0]]),b=sub(X[f[2]],X[f[0]]),q=sub(x,X[f[0]]);double aa=dot(a,a),ab=dot(a,b),bb=dot(b,b),det=aa*bb-ab*ab;
  if(det<1e-20)throw std::runtime_error("Degenerate particle triangle");double l1=(bb*dot(q,a)-ab*dot(q,b))/det,l2=(aa*dot(q,b)-ab*dot(q,a))/det;return {1-l1-l2,l1,l2};
 }
 V walk(int face,V x,V delta,const vector<V>&X)const{
  for(int hop=0;hop<100;hop++){
   F f=mesh.f[face];V begin=bary(x,f,X),end=bary(add(x,delta),f,X);double fraction=1;int side=-1;
   for(int k=0;k<3;k++)if(end[k]<-1e-12){double den=begin[k]-end[k];double t=den>0?std::max(0.,begin[k])/den:0;if(t<fraction){fraction=t;side=k;}}
   if(side<0){double sum=0;for(double &v:end){v=std::max(0.,v);sum+=v;}V ref{};for(int k=0;k<3;k++)acc(ref,mesh.R[f[k]],end[k]/sum);return unit(ref);}
   x=add(x,mul(delta,fraction));delta=mul(delta,1-fraction);
   int ei=mesh.fe[face][(side+1)%3];auto e=mesh.edges[ei];int other=e.faces[0]==face?e.faces[1]:e.faces[0];auto g=mesh.f[other];
   V n1=unit(cross(sub(X[f[1]],X[f[0]]),sub(X[f[2]],X[f[0]]))),n2=unit(cross(sub(X[g[1]],X[g[0]]),sub(X[g[2]],X[g[0]]))),axis=unit(sub(X[e.b],X[e.a]));
   double c=std::clamp(dot(n1,n2),-1.,1.),sn=dot(axis,cross(n1,n2));delta=add(add(mul(delta,c),mul(cross(axis,delta),sn)),mul(axis,dot(axis,delta)*(1-c)));face=other;
  }
  throw std::runtime_error("Particle edge traversal limit; reduce timestep");
 }
 vector<V> vertexForce(const State&a)const{
  vector<V>f=a.gx;for(auto &v:f)v=mul(v,-1);
  // Flat Cartesian material-vertex measure and physical area measure per particle.
  // At fixed barycentric coordinates, d(log j_i)/dX = d(log A_face)/dX.
  if(p.T>0){vector<int>count(mesh.f.size());for(auto c:a.ch)count[c.loc.face]++;
   for(int k=0;k<(int)mesh.f.size();k++)if(count[k]){auto face=mesh.f[k];V cr=cross(sub(a.X[face[1]],a.X[face[0]]),sub(a.X[face[2]],a.X[face[0]]));double twice=norm(cr);V n=mul(cr,1/twice);
    for(int j=0;j<3;j++)acc(f[face[j]],cross(sub(a.X[face[(j+1)%3]],a.X[face[(j+2)%3]]),n),p.T*count[k]/twice);
   }
  }
  return f;
 }
 // r-adaptive mesh redistribution. This is a numerical reparameterization,
 // NOT an additional elastic force and NOT an equilibrium Monte Carlo move.
 V closest(V p,V a,V b,V c,V &lam)const {
  V n=cross(sub(b,a),sub(c,a));double nn=dot(n,n);V projected=sub(p,mul(n,dot(sub(p,a),n)/nn));
  V ab=sub(b,a),ac=sub(c,a),v=sub(projected,a);double aa=dot(ab,ab),bb=dot(ac,ac),cc=dot(ab,ac),det=aa*bb-cc*cc;
  double l1=(bb*dot(v,ab)-cc*dot(v,ac))/det,l2=(aa*dot(v,ac)-cc*dot(v,ab))/det;
  if(l1>=0&&l2>=0&&l1+l2<=1){lam={1-l1-l2,l1,l2};return projected;}
  V vertices[]={a,b,c},best{};double score=INFINITY;
  for(int k=0;k<3;k++){int j=(k+1)%3;V edge=sub(vertices[j],vertices[k]);double t=std::clamp(dot(sub(p,vertices[k]),edge)/dot(edge,edge),0.,1.);V x=add(vertices[k],mul(edge,t));double ds=dot(sub(p,x),sub(p,x));if(ds<score){score=ds;best=x;lam={0,0,0};lam[k]=1-t;lam[j]=t;}}
  return best;
 }
 double volume(const vector<V>&X)const {double v=0;for(auto f:mesh.f)v+=dot(X[f[0]],cross(X[f[1]],X[f[2]]))/6;return v;}
 vector<V> vertexNormals(const vector<V>&X)const {vector<V> n(X.size());for(auto f:mesh.f){V cr=cross(sub(X[f[1]],X[f[0]]),sub(X[f[2]],X[f[0]]));for(int i:f)acc(n[i],cr);}for(auto &x:n)x=unit(x);return n;}
 double distortion(const vector<V>&X)const {double sum=0;for(auto f:mesh.f){V a=sub(X[f[1]],X[f[0]]),b=sub(X[f[2]],X[f[0]]),c=sub(X[f[2]],X[f[1]]);double q=2*sqrt(3.)*norm(cross(a,b))/(dot(a,a)+dot(b,b)+dot(c,c));if(q<1e-8)return INFINITY;sum+=pow(1/q-1,2);}return sum;}
 bool redistribute(){
  if(sphere||p.ms==0||meshInterval==0)return false;
  auto normal=vertexNormals(s.X);vector<vector<int>> adj(s.X.size());for(auto e:mesh.edges){adj[e.a].push_back(e.b);adj[e.b].push_back(e.a);}
  vector<V> direction(s.X.size());double h=s.geo.meanEdge,objective=distortion(s.X);
  vector<V> gradQuality(s.X.size());
  for(auto f:mesh.f){V ab=sub(s.X[f[1]],s.X[f[0]]),ac=sub(s.X[f[2]],s.X[f[0]]),bc=sub(s.X[f[2]],s.X[f[1]]),cr=cross(ab,ac);double twice=norm(cr),sum=dot(ab,ab)+dot(ac,ac)+dot(bc,bc),q=2*sqrt(3.)*twice/sum;V n=mul(cr,1/twice);
   for(int k=0;k<3;k++){int i=f[k],j=f[(k+1)%3],l=f[(k+2)%3];V gradLogA=mul(cross(sub(s.X[j],s.X[l]),n),1/twice),gradLogSum=mul(sub(mul(s.X[i],2),add(s.X[j],s.X[l])),2/sum);acc(gradQuality[i],sub(gradLogA,gradLogSum),-2*(1/q-1)/q);}
  }
  for(int i=0;i<(int)s.X.size();i++){
   V delta=mul(gradQuality[i],-meshRelax*h*h/adj[i].size());delta=sub(delta,mul(normal[i],dot(delta,normal[i])));
   if(norm(delta)>meshShift*h)delta=mul(delta,meshShift*h/norm(delta));direction[i]=delta;
  }
  auto oldPhysical=physical(s);double oldV=s.geo.volume,oldA=s.geo.area;
  for(int attempt=0;attempt<10;attempt++){
   double scale=pow(.5,attempt);auto X=s.X;
   for(int i=0;i<(int)X.size();i++){
    V delta=mul(direction[i],scale),e1=unit(cross(normal[i],std::abs(normal[i][2])>.9?V{1,0,0}:V{0,0,1})),e2=cross(normal[i],e1);M lhs{};V rhs{};
    // Local quadratic height fit reduces curvature shrinkage during redistribution.
    for(int j:adj[i]){V edge=sub(s.X[j],s.X[i]);double x=dot(edge,e1),y=dot(edge,e2),z=dot(edge,normal[i]);V row{x*x,x*y,y*y};for(int a=0;a<3;a++){rhs[a]+=row[a]*z;for(int b=0;b<3;b++)lhs[3*a+b]+=row[a]*row[b];}}
    double reg=1e-9*pow(h,4);for(int k=0;k<3;k++)lhs[4*k]+=reg;
    double height=0;try{V fit=mv(inv(lhs),rhs);double x=dot(delta,e1),y=dot(delta,e2);height=fit[0]*x*x+fit[1]*x*y+fit[2]*y*y;}catch(...){}
    X[i]=add(X[i],add(delta,mul(normal[i],height)));
   }
   try{
    // Preserve the volume BEFORE redistribution, not a prescribed volume.
    // Hence pressure-driven physical volume changes remain untouched.
    for(int it=0;it<8;it++){
     double dv=volume(X)-oldV;if(std::abs(dv)<1e-12*oldV)break;vector<V> gv(X.size());
     for(auto f:mesh.f)for(int k=0;k<3;k++)acc(gv[f[k]],cross(X[f[(k+1)%3]],X[f[(k+2)%3]]),1./6);
     double den=0;for(int i=0;i<(int)X.size();i++)den+=dot(gv[i],normal[i]);if(std::abs(den)<1e-12)throw std::runtime_error("Remesh volume correction singular");
     for(int i=0;i<(int)X.size();i++)acc(X[i],normal[i],-dv/den);
    }
    Geo geo=geometry(X,mesh,p);double newObjective=distortion(X);
    if(newObjective>=objective-1e-12||std::abs(geo.area-oldA)>meshAreaTolerance*oldA||std::abs(geo.volume-oldV)>1e-9*oldV)throw std::runtime_error("Remesh geometric budget");
    vector<V> u(s.u.size());double maxJump=0,totalJump=0;
    for(int i=0;i<(int)u.size();i++){
     double best=INFINITY;V ref{};
     // Restrict mapping to the old face and its vertex-neighborhood. This avoids
     // transferring a particle across nearby, disconnected membrane sheets.
     auto oldFace=mesh.f[s.ch[i].loc.face];
     for(auto f:mesh.f){bool local=false;for(int a:f)for(int b:oldFace)if(a==b)local=true;if(!local)continue;
      V lam;V x=closest(oldPhysical[i],X[f[0]],X[f[1]],X[f[2]],lam);double ds=norm(sub(x,oldPhysical[i]));
      if(ds<best){best=ds;ref=point(mesh.R,f,lam);}
     }
     maxJump=std::max(maxJump,best);totalJump+=best;u[i]=unit(ref);
    }
    if(maxJump>meshMapTolerance*h)throw std::runtime_error("Remesh particle mapping budget");
    if(clearance(X,mesh)<=1e-6)throw std::runtime_error("Remesh collision");
    State next=state(std::move(X),std::move(u),mesh,p,W);next.surfaceSteps=s.surfaceSteps;double de=next.energy-s.energy;
    double energyScale=std::abs(s.pair.energy)+std::abs(s.geo.energy)+p.T*s.u.size()+1;
    if(std::abs(de)>meshEnergyTolerance*energyScale)throw std::runtime_error("Remesh energy budget");
    meshEvents++;meshMaxJump=std::max(meshMaxJump,maxJump);meshSumJump+=totalJump/oldPhysical.size();meshVolumeError+=std::abs(next.geo.volume-oldV);meshAreaError+=next.geo.area-oldA;meshEnergyError+=de;meshLastJump=maxJump;meshBefore=s.geo.quality;meshAfter=next.geo.quality;s=std::move(next);meshStatus="redistributed";return true;
   }catch(const std::exception&err){meshBacktracks++;meshStatus=err.what();}
  }
  return false;
 }
 int requiredSurfaceSteps(const State&a,double h)const {
  if(p.ms==0||sphere)return 1;if(surfaceSubsteps>0)return surfaceSubsteps;
  int nv=a.X.size();vector<double>A(nv),weights(mesh.edges.size()),diag(nv),rows(nv);
  for(int k=0;k<(int)mesh.f.size();k++){auto f=mesh.f[k];V cr=cross(sub(a.X[f[1]],a.X[f[0]]),sub(a.X[f[2]],a.X[f[0]]));double twice=norm(cr);for(int j=0;j<3;j++){int i=f[j];A[i]+=twice/6;weights[mesh.fe[k][(j+1)%3]]+=.5*dot(sub(a.X[f[(j+1)%3]],a.X[i]),sub(a.X[f[(j+2)%3]],a.X[i]))/twice;}}
  for(int k=0;k<(int)mesh.edges.size();k++){auto e=mesh.edges[k];double w=weights[k];diag[e.a]+=w;diag[e.b]+=w;rows[e.a]+=std::abs(w);rows[e.b]+=std::abs(w);}
  double maxRowOverArea=0,maxMuRow=0;for(int i=0;i<nv;i++){rows[i]+=std::abs(diag[i]);maxRowOverArea=std::max(maxRowOverArea,rows[i]/A[i]);maxMuRow=std::max(maxMuRow,mu[i]*rows[i]);}
  double bound=p.kappa*maxRowOverArea*maxMuRow;if(tetherK>0){double maxMu=0;for(double v:mu)maxMu=std::max(maxMu,v);bound+=12*tetherK/(tetherMin*tetherMin)*maxMu;}
  int n=1;while(n<1048576&&h*bound/n>surfaceCFL)n*=2;return n;
 }
 State trial(const State&a,const Noise&dw,double h){
  auto X=a.X;vector<V>u(a.u.size());double shift=0;
  if(sphere){for(int i=0;i<(int)u.size();i++)u[i]=unit(add(add(a.u[i],mul(a.gu[i],-h*particleMobility/(radius*radius))),mul(dw.u[i],sqrt(2*p.T*particleMobility)/radius)));return evaluate(std::move(X),std::move(u));}
  int ns=dw.sx.empty()?1:dw.sx.size();
  if(p.ms>0){
   if(surfaceSubsteps==0&&requiredSurfaceSteps(a,h)>ns)throw std::runtime_error("Surface stiffness requires a finer Brownian path");
   State stage;stage.X=X;stage.geo=a.geo;stage.ch=a.ch;stage.gx=a.gx;
   for(int j=0;j<ns;j++){
    if(j){stage.X=X;stage.geo=geometry(X,mesh,p);stage.gx=stage.geo.grad;for(int i=0;i<(int)X.size();i++)acc(stage.gx[i],a.pair.gx[i]);}
    auto force=vertexForce(stage);
    for(int i=0;i<(int)X.size();i++){V noise=dw.sx.empty()?dw.x[i]:dw.sx[j][i];V d=add(mul(force[i],h/ns*mu[i]),mul(noise,sqrt(2*p.T*mu[i])));acc(X[i],d);shift=std::max(shift,norm(sub(X[i],a.X[i])));}
   }
  }
  for(int i=0;i<(int)u.size();i++){auto c=a.ch[i];V n=a.geo.normals[c.loc.face],thermal=sub(dw.u[i],mul(n,dot(dw.u[i],n)));V delta=add(mul(mv(tr(c.Q),a.gu[i]),-h*particleMobility),mul(thermal,sqrt(2*p.T*particleMobility)));u[i]=walk(c.loc.face,c.x,delta,a.X);}
  State b=state(std::move(X),std::move(u),mesh,p,W);b.surfaceSteps=a.surfaceSteps+(p.ms>0?ns:0);
  if(p.ms>0){double oldGap=clearance(a.X,mesh),newGap=clearance(b.X,mesh);if(newGap<=1e-6||shift>.2*std::min(oldGap,newGap)||shift>.15*std::min(a.geo.meanEdge,b.geo.meanEdge))throw std::runtime_error("Surface displacement/clearance requires smaller timestep");}
  return b;
 }
 Noise draw(double h){Noise w;w.x.resize(s.X.size());w.u.resize(s.u.size());if(p.T>0){if(p.ms>0)for(auto &v:w.x)v=mul(noise(),sqrt(h));for(auto &v:w.u)v=mul(noise(),sqrt(h));}
  int ns=std::min(4096,requiredSurfaceSteps(s,h));w.sx.resize(ns,vector<V>(w.x.size()));auto remaining=w.x;
  for(int j=0;j<ns;j++)for(int i=0;i<(int)w.x.size();i++){
   if(j==ns-1){w.sx[j][i]=remaining[i];continue;}
   double fraction=1./(ns-j);V bridge=p.T>0&&p.ms>0?mul(noise(),sqrt(h/ns*(1-fraction))):V{};w.sx[j][i]=add(mul(remaining[i],fraction),bridge);remaining[i]=sub(remaining[i],w.sx[j][i]);
  }return w;
 }
 std::pair<Noise,Noise> split(const Noise&w,double h){Noise a=w,b=w;
  if(w.sx.size()>1){int half=w.sx.size()/2;a.sx.assign(w.sx.begin(),w.sx.begin()+half);b.sx.assign(w.sx.begin()+half,w.sx.end());a.x.assign(w.x.size(),V{});b.x=a.x;for(auto stage:a.sx)for(int i=0;i<(int)a.x.size();i++)acc(a.x[i],stage[i]);for(auto stage:b.sx)for(int i=0;i<(int)b.x.size();i++)acc(b.x[i],stage[i]);}
  else {if(p.T>0&&p.ms>0)for(int i=0;i<(int)w.x.size();i++){V bridge=mul(noise(),sqrt(h/4));a.x[i]=add(mul(w.x[i],.5),bridge);b.x[i]=sub(w.x[i],a.x[i]);}a.sx={a.x};b.sx={b.x};}
  if(p.T>0)for(int i=0;i<(int)w.u.size();i++){V bridge=mul(noise(),sqrt(h/4));a.u[i]=add(mul(w.u[i],.5),bridge);b.u[i]=sub(w.u[i],a.u[i]);}return {a,b};
 }
 double difference(const State&start,const State&a,const State&b)const{
  double error=0;auto x0=physical(start),x1=physical(a),x2=physical(b);
  auto check=[&](V p0,V p1,V p2){double tol=atol+rtol*std::max(norm(sub(p1,p0)),norm(sub(p2,p0)));error=std::max(error,norm(sub(p1,p2))/tol);};
  for(int i=0;i<(int)a.X.size();i++)check(start.X[i],a.X[i],b.X[i]);for(int i=0;i<(int)x1.size();i++)check(x0[i],x1[i],x2[i]);return error;
 }
 State integrate(const State&start,const Noise&w,double h,int depth){
  State coarse;bool valid=true;std::string reason;
  try{coarse=trial(start,w,h);}catch(const std::exception&e){valid=false;reason=e.what();}
  if(!adaptive&&valid){substeps++;minSubstep=std::min(minSubstep,h);return coarse;}
  auto halves=split(w,h);State middle,fine;bool fineValid=true;
  if(adaptive&&valid){try{middle=trial(start,halves.first,h/2);fine=trial(middle,halves.second,h/2);}catch(const std::exception&e){fineValid=false;reason=e.what();}
   if(fineValid){double err=difference(start,coarse,fine);lastErrorNorm=err;if(err<=1){substeps+=2;minSubstep=std::min(minSubstep,h/2);return fine;}reason="Local displacement error exceeds tolerance";}
  }
  retries++;if(depth>=maxDepth)throw std::runtime_error("Adaptive integration exhausted subdivisions: "+reason+". No physical time was advanced for this macro step.");
  State first=integrate(start,halves.first,h/2,depth+1);return integrate(first,halves.second,h/2,depth+1);
 }
 // Dynamic triangulation (Gompper and Kroll 2004, Sec. 3.2.1): exchange the diagonal of two adjacent triangles.
 // Uniform edge choice is symmetric (fixed edge count at fixed genus and vertex number). Particles keep their
 // reference-atlas coordinates, so the ratio exp(dlogw) of their physical area Jacobians enters the acceptance.
 // Two-stage (factorized) Metropolis: stage 1 uses the surface energy (bending, elasticity, gas, tether, bead)
 // and dlogw; only proposals passing it pay for the global pair-energy recomputation in stage 2. The product
 // min(1,r1) min(1,r2) satisfies detailed balance for the target exp(-E/T) w with E = E_surface + E_pair.
 bool proposeFlip(int forcedIndex=-1){
  flipTries++;std::uniform_int_distribution<int>pick(0,int(mesh.edges.size())-1);std::uniform_real_distribution<double>U(0,1);
  int index=forcedIndex<0?pick(flipRng):forcedIndex;double logU1=log(std::max(1e-300,U(flipRng))),logU2=log(std::max(1e-300,U(flipRng)));
  auto edge=mesh.edges[index];int i=edge.faces[0],j=edge.faces[1],a=edge.a,b=edge.b;
  auto opposite=[&](F face){for(int v:face)if(v!=a&&v!=b)return v;return -1;};int c=opposite(mesh.f[i]),d=opposite(mesh.f[j]);
  if(c<0||d<0||c==d){flipInvalid++;return false;}
  for(const auto&x:mesh.edges)if(x.a==std::min(c,d)&&x.b==std::max(c,d)){flipInvalid++;return false;}   // also excludes degree-3 endpoints
  V sides=cross(mesh.R[c],mesh.R[d]);if(dot(sides,mesh.R[a])*dot(sides,mesh.R[b])>=-1e-14){flipInvalid++;return false;}   // reference atlas stays valid
  auto faces=mesh.f;faces[i]={c,d,a};faces[j]={d,c,b};
  try{
   Mesh candidate(mesh.R,faces,mesh.portals);
   Geo g;double logw;
   try{g=geometry(s.X,candidate,p);logw=g.logw;for(auto uu:s.u)logw+=chart(uu,candidate,s.X,candidate.locate(uu)).logj;}
   catch(const std::runtime_error&err){flipInvalid++;return false;}   // geometric exclusions have zero target weight
   double dE1=g.energy-s.geo.energy,dlw=logw-s.logw;
   if(!(logU1<std::min(0.,dlw-dE1/p.T)))return false;
   flipStage1++;
   double newGap=clearance(s.X,candidate);if(newGap<=1e-6){flipInvalid++;return false;}
   State trial=state(s.X,s.u,candidate,p,W);
   double dE2=trial.pair.energy-s.pair.energy;
   if(!(logU2<std::min(0.,-dE2/p.T)))return false;
   trial.surfaceSteps=s.surfaceSteps;mesh=std::move(candidate);s=std::move(trial);gap=newGap;flipAccepted++;return true;
  }catch(const std::exception&err){flipErrors++;lastFlipError=err.what();return false;}
 }
 void flips(){if(flipRate<=0||sphere||p.T<=0)return;std::poisson_distribution<long long>P(flipRate*mesh.edges.size()*p.dt);long long n=P(flipRng);for(long long k=0;k<n;k++)proposeFlip();}
 void step(){auto rng0=rng;auto normal0=normal;auto sub0=substeps;auto old=physical(s);minSubstep=p.dt;lastErrorNorm=0;
  try{Noise w=draw(p.dt);State next=integrate(s,w,p.dt,0);s=std::move(next);steps++;accepted=steps;time+=p.dt;if(meshInterval>0&&steps%meshInterval==0){try{redistribute();}catch(const std::exception&e){meshStatus=std::string("Redistribution skipped: ")+e.what();}}auto now=physical(s);for(int i=0;i<(int)now.size();i++)velocity[i]=mul(sub(now[i],old[i]),1/p.dt);gap=sphere?gap:clearance(s.X,mesh);lastError.clear();}
  catch(const std::exception&e){rng=rng0;normal=normal0;substeps=sub0;lastError=e.what();throw;}
 }
};

static std::unique_ptr<Engine>engine;static std::string error;
} // private numerical implementation: enables cross-function optimization
extern "C"{
const char* fbp_error(){return error.c_str();}
int fbp_init(int nv,int nf,int N,int portals,const double*R,const int*Fdata,const double*X,const double*u,const double*W,const double*par,unsigned seed){try{if(nv<4||nv>10242||nf<4||N<1||N>2000||!(portals==1||portals==2||portals==4))throw std::runtime_error("Unsupported size");vector<V>r(nv),x(nv),q(N);vector<F>f(nf);for(int i=0;i<nv;i++)for(int k=0;k<3;k++){r[i][k]=R[3*i+k];x[i][k]=X[3*i+k];}for(int i=0;i<nf;i++)for(int k=0;k<3;k++){int a=Fdata[3*i+k];if(a<0||a>=nv)throw std::runtime_error("Invalid vertex index");f[i][k]=a;}for(int i=0;i<N;i++)for(int k=0;k<3;k++)q[i][k]=u[3*i+k];Params p{par[0],par[1],par[2],par[3],par[4],par[5],par[6],par[7],par[8],par[9],par[10],par[11],par[12]};if(p.dt<=0||p.T<0||p.ms<0||p.eps<0||p.kappa<0)throw std::runtime_error("Invalid parameters");engine=std::make_unique<Engine>(Mesh(r,f,portals),p,x,q,vector<double>(W,W+N*N),seed);error.clear();return 0;}catch(const std::exception&e){error=e.what();return -1;}}
int fbp_step(int n){try{if(!engine)throw std::runtime_error("Initialize first");for(int k=0;k<n;k++){engine->step();engine->flips();}return 0;}catch(const std::exception&e){error=e.what();return -1;}}
int fbp_output(double*X,double*u,int*Fdata,double*gu,double*gx,double*vel,double*per,double*stats){if(!engine)return -1;auto&e=*engine;for(int i=0;i<(int)e.s.X.size();i++)for(int k=0;k<3;k++){X[3*i+k]=e.s.X[i][k];gx[3*i+k]=e.s.gx[i][k];}for(int i=0;i<(int)e.s.u.size();i++){for(int k=0;k<3;k++){u[3*i+k]=e.s.u[i][k];gu[3*i+k]=e.s.gu[i][k];vel[3*i+k]=e.velocity[i][k];}per[i]=e.s.pair.per[i];}for(int i=0;i<(int)e.mesh.f.size();i++)for(int k=0;k<3;k++)Fdata[3*i+k]=e.mesh.f[i][k];double ss[]={e.time,double(e.steps),double(e.accepted),double(e.rejected),double(e.flipTries),double(e.flipAccepted),e.s.energy,e.s.pair.energy,e.s.geo.energy,e.s.geo.area,e.s.geo.volume,e.s.geo.quality,e.gap,e.lastAlpha,e.s.logw};std::copy(ss,ss+15,stats);return 0;}
}

extern "C" int fbp_configure(double atol,double rtol,int depth,int sphere,int adaptive){try{if(!engine)throw std::runtime_error("Initialize first");engine->configure(atol,rtol,depth,sphere,adaptive);return 0;}catch(const std::exception&e){error=e.what();return -1;}}
extern "C" int fbp_physical(double*out){if(!engine)return -1;auto x=engine->physical(engine->s);for(int i=0;i<(int)x.size();i++)for(int k=0;k<3;k++)out[3*i+k]=x[i][k];return 0;}
extern "C" int fbp_diagnostics(double*out){if(!engine)return -1;auto &e=*engine;double values[]={double(e.substeps),double(e.retries),e.minSubstep,e.lastErrorNorm};std::copy(values,values+4,out);return 0;}

extern "C" int fbp_mesh_options(int interval,double relax,double shift,double mapTolerance,double areaTolerance,double energyTolerance){if(!engine||interval<0||relax<0||relax>1||shift<=0||mapTolerance<=0||areaTolerance<=0||energyTolerance<=0)return -1;engine->meshInterval=interval;engine->meshRelax=relax;engine->meshShift=shift;engine->meshMapTolerance=mapTolerance;engine->meshAreaTolerance=areaTolerance;engine->meshEnergyTolerance=energyTolerance;return 0;}
extern "C" int fbp_mesh_diagnostics(double*out){if(!engine)return -1;auto&e=*engine;double a[]={double(e.meshEvents),double(e.meshBacktracks),e.meshMaxJump,e.meshSumJump,e.meshVolumeError,e.meshAreaError,e.meshEnergyError,e.meshLastJump,e.meshBefore,e.meshAfter};std::copy(a,a+10,out);return 0;}

extern "C" const char* fbp_mesh_status(){return engine?engine->meshStatus.c_str():"not initialized";}

static std::string checkpoint_buffer;
extern "C" const char* fbp_checkpoint(){
 if(!engine)return nullptr;auto&e=*engine;std::ostringstream out;out<<std::setprecision(17)<<"FBP_NATIVE_3 "<<e.s.X.size()<<" "<<e.s.u.size()<<" "<<e.time<<" "<<e.steps<<" "<<e.substeps<<" "<<e.retries<<" "<<e.minSubstep<<" "<<e.lastErrorNorm<<" "<<e.meshEvents<<" "<<e.meshBacktracks<<" "<<e.meshMaxJump<<" "<<e.meshSumJump<<" "<<e.meshVolumeError<<" "<<e.meshAreaError<<" "<<e.meshEnergyError<<" "<<e.meshLastJump<<" "<<e.meshBefore<<" "<<e.meshAfter<<" "<<e.s.surfaceSteps<<" ";
 for(double mu:e.mu)out<<mu<<" ";for(auto v:e.velocity)for(double x:v)out<<x<<" ";out<<e.rng<<" "<<e.normal<<" "<<std::quoted(e.meshStatus);checkpoint_buffer=out.str();return checkpoint_buffer.c_str();
}
extern "C" int fbp_restore(const char*data){
 try{if(!engine)throw std::runtime_error("Initialize checkpoint geometry first");auto&e=*engine;std::istringstream in(data);std::string tag;size_t nv,np;in>>tag>>nv>>np;if(tag!="FBP_NATIVE_3"||nv!=e.s.X.size()||np!=e.s.u.size())throw std::runtime_error("Checkpoint shape/version mismatch");
 in>>e.time>>e.steps>>e.substeps>>e.retries>>e.minSubstep>>e.lastErrorNorm>>e.meshEvents>>e.meshBacktracks>>e.meshMaxJump>>e.meshSumJump>>e.meshVolumeError>>e.meshAreaError>>e.meshEnergyError>>e.meshLastJump>>e.meshBefore>>e.meshAfter>>e.s.surfaceSteps;
 for(auto &mu:e.mu)in>>mu;for(auto &v:e.velocity)for(auto &x:v)in>>x;in>>e.rng>>e.normal>>std::quoted(e.meshStatus);if(!in)throw std::runtime_error("Incomplete checkpoint");e.accepted=e.steps;return 0;
 }catch(const std::exception&e){error=e.what();return -1;}
}

extern "C" int fbp_bending_mode(int mode){try{if(!engine||(mode!=0&&mode!=1))throw std::runtime_error("Invalid bending discretization");engine->p.bendingModel=mode;engine->s=engine->evaluate(engine->s.X,engine->s.u);return 0;}catch(const std::exception&e){error=e.what();return -1;}}

extern "C" int fbp_surface_options(int substeps,double cfl){if(!engine||substeps<0||substeps>4096||(substeps>0&&(substeps&(substeps-1)))||cfl<=0)return -1;engine->surfaceSubsteps=substeps;engine->surfaceCFL=cfl;return 0;}
extern "C" double fbp_surface_steps(){return engine?double(engine->s.surfaceSteps):0;}
extern "C" int fbp_tether(double lmin,double lmax,double k,double bead){try{if(!engine)throw std::runtime_error("Initialize first");if(k<0||(k>0&&!(lmin>0&&lmax>lmin&&bead>=0)))throw std::runtime_error("Invalid tether parameters");tetherMin=lmin;tetherMax=lmax;tetherK=k;beadMin=bead;engine->s=engine->evaluate(engine->s.X,engine->s.u);return 0;}catch(const std::exception&e){error=e.what();return -1;}}
extern "C" int fbp_flip_options(double ratePerEdge,unsigned long long seed){if(!engine||ratePerEdge<0)return -1;engine->flipRate=ratePerEdge;engine->flipRng.seed(seed);return 0;}
extern "C" int fbp_flip_stats(double*out){if(!engine)return -1;auto&e=*engine;double v[]={double(e.flipTries),double(e.flipStage1),double(e.flipAccepted),double(e.flipInvalid),double(e.flipErrors),e.s.geo.tether};std::copy(v,v+6,out);return 0;}
extern "C" const char* fbp_flip_error(){return engine?engine->lastFlipError.c_str():"";}

extern "C" int fbp_features(const double*q,double J){
 try{
  auto&e=*engine;int n=e.s.u.size();
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)
   e.W[i*n+j]=i==j?0:J/n*(q[3*i]*q[3*j]+q[3*i+1]*q[3*j+1]+q[3*i+2]*q[3*j+2]);
  e.s=e.evaluate(e.s.X,e.s.u);return 0;
 }catch(const std::exception&ex){error=ex.what();return -1;}
}
extern "C" void fbp_linearization(double*B,double*drift,double*mob){
 auto&e=*engine;auto force=e.vertexForce(e.s);
 for(size_t v=0;v<e.s.X.size();v++){mob[v]=e.mu[v];for(int a=0;a<3;a++)drift[3*v+a]=mob[v]*force[v][a];}
 for(size_t i=0;i<e.s.ch.size();i++){auto loc=e.s.ch[i].loc;
  for(int a=0;a<3;a++)B[i*e.s.X.size()+e.mesh.f[loc.face][a]]=loc.lam[a];}
}

extern "C" int noising_split(const double *xx,const double*uu) {
 try {auto&e=*engine; auto x=e.s.X,u=e.s.u;
 for(size_t i=0;i<x.size();i++)for(int j=0;j<3;j++)x[i][j]=xx[3*i+j];
 for(size_t i=0;i<u.size();i++)for(int j=0;j<3;j++)u[i][j]=uu[3*i+j];
 auto s=e.evaluate(x,u);double gap=clearance(x,e.mesh);
 if(gap<=1e-6)throw std::runtime_error("Noising split crossed membrane");
 e.s=std::move(s);e.gap=gap;return 0;
 } catch(const std::exception&ex){error=ex.what();return -1;}
}
extern "C" int try_link(int a,int b) {
 auto&e=*engine;if(a>b)std::swap(a,b);
 for(size_t i=0;i<e.mesh.edges.size();i++)if(e.mesh.edges[i].a==a && e.mesh.edges[i].b==b)return e.proposeFlip(i)?1:0;
 return -1;
}

extern "C" int pilot_euler(){
 try{auto&e=*engine;const auto&a=e.s;auto x=a.X,u=a.u;double h=e.p.dt;
 auto force=e.vertexForce(a);
 for(size_t i=0;i<x.size();i++)acc(x[i],add(mul(force[i],h*e.mu[i]),mul(e.noise(),sqrt(2*h*e.p.T*e.mu[i]))));
 for(size_t i=0;i<u.size();i++){auto c=a.ch[i];auto n=a.geo.normals[c.loc.face];auto dw=e.noise();
 V delta=add(mul(mv(tr(c.Q),a.gu[i]),-h*particleMobility),mul(sub(dw,mul(n,dot(dw,n))),sqrt(2*h*e.p.T*particleMobility)));
 u[i]=e.walk(c.loc.face,c.x,delta,a.X);}
 if(clearance(x,e.mesh)<=0)return 1;
 auto ns=e.evaluate(x,u);e.s=std::move(ns);return 0;
 }catch(const std::exception&){return 1;}
}

extern "C" int set_memory_weights(double f,double p){try{faceWeight=f;particleWeight=p;engine->s=engine->evaluate(engine->s.X,engine->s.u);return 0;}catch(const std::exception&ex){error=ex.what();return -1;}}
extern "C" void target_radial_load(double*out){auto &e=*engine;auto f=e.vertexForce(e.s);for(size_t i=0;i<f.size();i++)out[i]=dot(f[i],e.mesh.R[i]);}
extern "C" int registered_step(const double*height,const double*load,double stiffness){
 try{auto &e=*engine;const auto &s=e.s;auto x=s.X,u=s.u;auto force=e.vertexForce(s);
 for(size_t i=0;i<x.size();i++){
  V r=e.mesh.R[i],w=e.noise();double h=e.p.dt,mu=e.mu[i],sigma=sqrt(2*h*mu*e.p.T);
  double omega=mu*stiffness*h,g=-expm1(-omega),rad=dot(force[i],r),wr=dot(w,r);
  double dz=g*(height[i]-dot(x[i],r)+(rad-load[i])/stiffness)+sqrt(e.p.T/stiffness*(-expm1(-2*omega)))*wr;
  acc(x[i],sub(force[i],mul(r,rad)),mu*h);acc(x[i],sub(w,mul(r,wr)),sigma);acc(x[i],r,dz);
 }
 for(size_t i=0;i<u.size();i++){auto c=s.ch[i];auto n=s.geo.normals[c.loc.face],w=e.noise();V delta=add(mul(mv(tr(c.Q),s.gu[i]),-e.p.dt*particleMobility),mul(sub(w,mul(n,dot(w,n))),sqrt(2*e.p.dt*e.p.T*particleMobility)));u[i]=e.walk(c.loc.face,c.x,delta,s.X);}
 if(clearance(x,e.mesh)<=0)throw std::runtime_error("invalid radial mesh");
 e.s=e.evaluate(x,u);return 0;
 }catch(const std::exception&ex){error=ex.what();return -1;}
}
