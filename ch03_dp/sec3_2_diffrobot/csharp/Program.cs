// Synchronous Bellman iteration and A* on the same differential-drive graph.
using System.Diagnostics;
using System.Text.Json;
const int W=20,H=14,N=W*H*4,Inf=1_000_000;
static int Id(int x,int y,int h)=>(y*20+x)*4+h;
static (int x,int y,int h) Decode(int s)=>(s/4%20,s/4/20,s%4);
static bool Blocked(int x,int y)=>(x==9&&y<=10&&y!=7)||(x==14&&y>=3&&y!=10);
int[] dx={1,0,-1,0},dy={0,1,0,-1};
int[][] next=new int[N][];
for(int s=0;s<N;s++){
 var (x,y,h)=Decode(s); if(Blocked(x,y)||(x==18&&y==12)){next[s]=[];continue;}
 int xx=x+dx[h],yy=y+dy[h];
 next[s]=[xx>=0&&xx<W&&yy>=0&&yy<H&&!Blocked(xx,yy)?Id(xx,yy,h):-1,Id(x,y,(h+1)%4),Id(x,y,(h+3)%4)];
}
(int[],int) Solve(int workers){
 int[] old=Enumerable.Range(0,N).Select(s=>{var(x,y,_)=Decode(s);return x==18&&y==12?0:Inf;}).ToArray();
 for(int sweep=1;sweep<=N;sweep++){
  int[] curr=new int[N];
  void Backup(int s){var(x,y,_)=Decode(s); if(Blocked(x,y)){curr[s]=Inf;return;} if(x==18&&y==12){curr[s]=0;return;}
   int best=Inf;foreach(int q in next[s])if(q>=0)best=Math.Min(best,old[q]+1);curr[s]=Math.Min(Inf,best);}
  if(workers==1)for(int s=0;s<N;s++)Backup(s);else Parallel.For(0,N,new ParallelOptions{MaxDegreeOfParallelism=workers},Backup);
  if(curr.SequenceEqual(old))return(curr,sweep);old=curr;
 }
 throw new Exception("Bellman iteration did not converge");
}
var timings=new Dictionary<string,double>();int[]? reference=null;int sweeps=0;
foreach(int workers in new[]{1,2,4,8}){double[] times=new double[3]; for(int k=0;k<3;k++){
 var sw=Stopwatch.StartNew();var(v,n)=Solve(workers);sw.Stop();times[k]=sw.Elapsed.TotalSeconds;sweeps=n;
 if(reference is null)reference=v;else if(!v.SequenceEqual(reference))throw new Exception("parallel mismatch");}
 Array.Sort(times);timings[workers.ToString()]=times[1];}
int start=Id(1,1,0),current=start;var path=new List<(int,int,int)>{Decode(current)};
while(true){var(x,y,h)=Decode(current);if(x==18&&y==12)break;int best=next[current].Where(q=>q>=0).Min(q=>reference![q]);int q=next[current].First(q=>q>=0&&reference![q]==best);if(reference![q]+1!=reference[current])throw new Exception("invalid policy");current=q;path.Add(Decode(current));}
var pq=new PriorityQueue<(int state,int g),(int f,int g,int state)>();pq.Enqueue((start,0),(28,0,start));var dist=new Dictionary<int,int>{{start,0}};int astar=-1,expanded=0;
while(pq.TryDequeue(out var item,out _)){int s=item.state,g=item.g;if(g!=dist[s])continue;expanded++;var(x,y,h)=Decode(s);if(x==18&&y==12){astar=g;break;}foreach(var q in next[s]){if(q<0)continue;int ng=g+1;if(dist.TryGetValue(q,out var old)&&ng>=old)continue;dist[q]=ng;var(qx,qy,_)=Decode(q);pq.Enqueue((q,ng),(ng+Math.Abs(qx-18)+Math.Abs(qy-12),ng,q));}}
if(astar!=path.Count-1)throw new Exception("A* disagrees");
var data=new{cost=astar,sweeps,finite_states=reference!.Count(v=>v<Inf),value_checksum=reference!.Where(v=>v<Inf).Sum(),astar_expanded=expanded,values=reference,seconds=timings,environment=System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription};
string result=JsonSerializer.Serialize(data,new JsonSerializerOptions{WriteIndented=true});Console.WriteLine(result);
File.WriteAllText(Path.Combine(AppContext.BaseDirectory,"robot_csharp.json"),result);
