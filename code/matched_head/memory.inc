// Equal-mass, one-dimensional optimal transport on fixed projections.
struct ProjectionMemory{
 vector<V> directions;vector<vector<double>> target;
 void prepare(int n,const double* points,int nd,const double* axes){
  directions.clear();target.clear();
  for(int k=0;k<nd;k++){
   V axis={axes[3*k],axes[3*k+1],axes[3*k+2]};directions.push_back(axis);
   vector<double> projected(n);
   for(int i=0;i<n;i++)projected[i]=points[3*i]*axis[0]+points[3*i+1]*axis[1]+points[3*i+2]*axis[2];
   std::sort(projected.begin(),projected.end());target.push_back(std::move(projected));
  }
 }
 double evaluate(const vector<V>&points,vector<V>&gradient,double stiffness)const{
  if(stiffness==0)return 0;
  double value=0,weight=stiffness/directions.size();
  vector<std::pair<double,int>> sorted(points.size());
  for(size_t k=0;k<directions.size();k++){
   const V&axis=directions[k];
   for(size_t i=0;i<points.size();i++)sorted[i]={dot(points[i],axis),int(i)};
   std::sort(sorted.begin(),sorted.end());
   for(size_t i=0;i<points.size();i++){
    double delta=sorted[i].first-target[k][i];value+=.5*weight*delta*delta;
    acc(gradient[sorted[i].second],axis,weight*delta);
   }
  }
  return value;
 }
};
static ProjectionMemory faceMemory,particleMemory;
static double faceWeight=0,particleWeight=0;
extern "C" void configure_target(int nf,const double*f,int np,const double*p,int nd,const double*d){
 faceMemory.prepare(nf,f,nd,d);particleMemory.prepare(np,p,nd,d);
}
