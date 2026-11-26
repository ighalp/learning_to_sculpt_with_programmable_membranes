// Exact bounding-box broad phase with strict transverse segment/face tests.
template<class FaceContainer> double clearance(const vector<V>&X,const FaceContainer&m){
 struct Cell{int x,y,z;bool operator==(const Cell&o)const{return x==o.x&&y==o.y&&z==o.z;}};
 struct Hash{size_t operator()(const Cell&c)const{return (unsigned(c.x)*73856093u)^(unsigned(c.y)*19349663u)^(unsigned(c.z)*83492791u);}};
 const double h=.055;std::unordered_map<Cell,vector<int>,Hash> cells;vector<int> stamp(m.f.size(),-1);
 for(int i=0;i<(int)m.f.size();++i){auto a=m.f[i];int lo[3],hi[3];for(int k=0;k<3;k++){lo[k]=int(floor(std::min({X[a[0]][k],X[a[1]][k],X[a[2]][k]})/h));hi[k]=int(floor(std::max({X[a[0]][k],X[a[1]][k],X[a[2]][k]})/h));}
 for(int x=lo[0];x<=hi[0];++x)for(int y=lo[1];y<=hi[1];++y)for(int z=lo[2];z<=hi[2];++z){auto& bucket=cells[{x,y,z}];for(int j:bucket){if(stamp[j]==i)continue;stamp[j]=i;auto b=m.f[j];int shared=0;for(int v:a)for(int w:b)shared+=v==w;if(shared>=2)continue;for(int k=0;k<3;++k)if(hits(X[a[k]],X[a[(k+1)%3]],X[b[0]],X[b[1]],X[b[2]])||hits(X[b[k]],X[b[(k+1)%3]],X[a[0]],X[a[1]],X[a[2]]))return 0;}bucket.push_back(i);}}
 return 1.;
}
