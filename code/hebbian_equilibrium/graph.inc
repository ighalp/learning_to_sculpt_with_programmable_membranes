// Piecewise-linear intrinsic paths restricted to the edge graph between two
// within-face straight segments. Differentiate the selected shortest route.
Pair edge_graph_pairs(const vector<V>& X,const Mesh& m,const vector<double>& W,
                      const vector<Chart>& ch,bool squared) {
 const int n=ch.size(), nv=X.size();
 Pair out; out.gu.resize(n);out.gx.resize(nv);out.per.resize(n);
 vector<V> particle_gradient(n);vector<double> load(m.edges.size());
 vector<vector<std::pair<int,int>>> neighbors(nv);vector<V> along;
 for(int k=0;k<(int)m.edges.size();++k){auto e=m.edges[k];along.push_back(sub(X[e.a],X[e.b]));
  neighbors[e.a].push_back({e.b,k});neighbors[e.b].push_back({e.a,k});}
 vector<double> length;for(auto d:along)length.push_back(norm(d));
 vector<F> face(n);vector<V> leg(n);
 for(int i=0;i<n;++i){face[i]=m.f[ch[i].loc.face];for(int p=0;p<3;++p)leg[i][p]=norm(sub(ch[i].x,X[face[i][p]]));}
 auto leg_force=[&](int i,int p,double slope){int v=face[i][p];if(leg[i][p]>1e-14){
  V g=mul(sub(ch[i].x,X[v]),slope/leg[i][p]);acc(particle_gradient[i],g,1);acc(out.gx[v],g,-1);}};
 for(int i=0;i<n-1;++i){
  vector<double> dist(nv,INFINITY),flux(nv);vector<int> parent(nv,-1),edge(nv,-1),origin(nv,-1),order;
  using Item=std::pair<double,int>;std::priority_queue<Item,vector<Item>,std::greater<Item>> heap;
  for(int p=0;p<3;++p){int v=face[i][p];dist[v]=leg[i][p];origin[v]=p;heap.push({dist[v],v});}
  while(!heap.empty()){auto [d,v]=heap.top();heap.pop();if(d!=dist[v])continue;order.push_back(v);
   for(auto [u,k]:neighbors[v])if(d+length[k]<dist[u]-1e-13){dist[u]=d+length[k];parent[u]=v;edge[u]=k;heap.push({dist[u],u});}}
  for(int j=i+1;j<n;++j){bool direct=ch[i].loc.face==ch[j].loc.face;
   int p=0;double d=INFINITY;
   if(direct)d=norm(sub(ch[i].x,ch[j].x));else for(int h=0;h<3;++h){
    double candidate=dist[face[j][h]]+leg[j][h];if(candidate<d){d=candidate;p=h;}}
   double w=W[i*n+j],energy=w*(squared?d*d:d),slope=w*(squared?2*d:1);
   out.energy+=energy;out.per[i]+=energy*.5;out.per[j]+=energy*.5;
   if(direct){if(d>1e-14){V g=mul(sub(ch[i].x,ch[j].x),slope/d);acc(particle_gradient[i],g,1);acc(particle_gradient[j],g,-1);}}
   else{flux[face[j][p]]+=slope;leg_force(j,p,slope);}
  }
  for(auto it=order.rbegin();it!=order.rend();++it){int v=*it;if(parent[v]<0)leg_force(i,origin[v],flux[v]);
   else{load[edge[v]]+=flux[v];flux[parent[v]]+=flux[v];}}
 }
 for(int k=0;k<(int)load.size();++k){auto e=m.edges[k];V g=mul(along[k],load[k]/length[k]);acc(out.gx[e.a],g,1);acc(out.gx[e.b],g,-1);}
 for(int i=0;i<n;++i){out.gu[i]=mv(tr(ch[i].J),particle_gradient[i]);for(int h=0;h<3;++h)acc(out.gx[face[i][h]],particle_gradient[i],ch[i].loc.lam[h]);}
 return out;
}
