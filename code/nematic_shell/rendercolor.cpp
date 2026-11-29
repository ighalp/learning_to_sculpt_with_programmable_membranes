#include <algorithm>
#include <cmath>
#include <vector>
// Orthographic z-buffer, with interpolated vertex intensity.
extern "C" void draw(unsigned char* img,int w,int h,const double* v,const double* light,const int* f,int nf){
  std::vector<double> depth(w*h,-1e20);
  for(int i=0;i<nf;i++){
    int ia=f[3*i],ib=f[3*i+1],ic=f[3*i+2];
    const double *a=v+3*ia,*b=v+3*ib,*c=v+3*ic;
    double dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],den=dx*ey-dy*ex;
    if(std::abs(den)<1e-10)continue;
    for(int y=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));y<h && y<=std::ceil(std::max({a[1],b[1],c[1]}));y++)
    for(int x=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));x<w && x<=std::ceil(std::max({a[0],b[0],c[0]}));x++){
      double px=x+.5-a[0],py=y+.5-a[1],u=(px*ey-py*ex)/den,t=(dx*py-dy*px)/den,s=1-u-t;
      if(std::min({s,u,t})<0)continue;
      double z=s*a[2]+u*b[2]+t*c[2];int k=y*w+x;if(z<=depth[k])continue;depth[k]=z;
      for(int j=0;j<3;j++){
        double intensity=s*light[3*ia+j]+u*light[3*ib+j]+t*light[3*ic+j];
        img[3*k+j]=(unsigned char)std::clamp(intensity,0.,255.);
      }
    }
  }
}
// Same z-buffer, writing the index of the visible face at each pixel (-1 for background).
extern "C" void draw_ids(int* ids,int w,int h,const double* v,const int* f,int nf){
  std::vector<double> depth(w*h,-1e20);
  for(int k=0;k<w*h;k++)ids[k]=-1;
  for(int i=0;i<nf;i++){
    int ia=f[3*i],ib=f[3*i+1],ic=f[3*i+2];
    const double *a=v+3*ia,*b=v+3*ib,*c=v+3*ic;
    double dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],den=dx*ey-dy*ex;
    if(std::abs(den)<1e-12)continue;
    for(int y=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));y<h && y<=std::ceil(std::max({a[1],b[1],c[1]}));y++)
    for(int x=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));x<w && x<=std::ceil(std::max({a[0],b[0],c[0]}));x++){
      double px=x+.5-a[0],py=y+.5-a[1],u=(px*ey-py*ex)/den,t=(dx*py-dy*px)/den,s=1-u-t;
      if(std::min({s,u,t})<0)continue;
      double z=s*a[2]+u*b[2]+t*c[2];int k=y*w+x;if(z<=depth[k])continue;depth[k]=z;ids[k]=i;
    }
  }
}
