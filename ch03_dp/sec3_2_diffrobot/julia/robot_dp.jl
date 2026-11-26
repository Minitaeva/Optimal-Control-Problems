# Synchronous Bellman iteration and A* on the same differential-drive graph.
using Base.Threads, Statistics, Printf
const W,H,INF=20,14,1_000_000
const N=W*H*4
const DIR=((1,0),(0,1),(-1,0),(0,-1))
idx(x,y,h)=(y*W+x)*4+h+1
function decode(i)
 s=i-1; h=s%4; cell=div(s,4); (cell%W,div(cell,W),h)
end
blocked(x,y)=(x==9 && y<=10 && y!=7)||(x==14 && y>=3 && y!=10)
function transitions()
 out=Vector{Vector{Int}}(undef,N)
 for s=1:N
  x,y,h=decode(s)
  if blocked(x,y)||(x,y)==(18,12);out[s]=Int[];continue;end
  dx,dy=DIR[h+1];xx,yy=x+dx,y+dy
  fwd=0<=xx<W && 0<=yy<H && !blocked(xx,yy) ? idx(xx,yy,h) : 0
  out[s]=[fwd,idx(x,y,mod(h+1,4)),idx(x,y,mod(h-1,4))]
 end
 out
end
const NEXT=transitions()
function solve(workers)
 old=[decode(s)[1:2]==(18,12) ? 0 : INF for s=1:N]
 for sweep=1:N
  new=fill(INF,N)
  function chunk(k)
   for s=div(N*(k-1),workers)+1:div(N*k,workers)
    x,y,h=decode(s)
    if blocked(x,y);new[s]=INF
    elseif (x,y)==(18,12);new[s]=0
    else;new[s]=min(INF,1+minimum(old[q] for q in NEXT[s] if q>0));end
   end
  end
  if workers==1;chunk(1)
  else; @sync for k=1:workers; Threads.@spawn chunk(k); end;end
  new==old && return new,sweep
  old=new
 end
 error("Bellman iteration did not converge")
end
function policy(v)
 s=idx(1,1,0);path=[decode(s)]
 while decode(s)[1:2]!=(18,12)
  choices=filter(>(0),NEXT[s]); vals=[v[q] for q in choices];q=choices[argmin(vals)]
  v[q]+1==v[s] || error("invalid policy")
  s=q;push!(path,decode(s))
 end
 path
end
function astar()
 s=idx(1,1,0);queue=[(28,0,s)];dist=Dict(s=>0);expanded=0
 while !isempty(queue)
  k=argmin(queue); f,g,s=splice!(queue,k);g!=dist[s] && continue;expanded+=1
  x,y,h=decode(s);(x,y)==(18,12) && return g,expanded
  for q in NEXT[s]
   q==0 && continue;ng=g+1;ng>=get(dist,q,INF) && continue
   dist[q]=ng;xx,yy,_=decode(q);push!(queue,(ng+abs(xx-18)+abs(yy-12),ng,q))
  end
 end
 error("no path")
end
function main()
 ref=nothing;sweeps=0;times=Dict{Int,Float64}()
 for workers in (1,2,4,8)
  workers>Threads.nthreads() && continue
  samples=Float64[]
  for rep=1:3
   start=time_ns();v,ns=solve(workers);push!(samples,(time_ns()-start)*1e-9);sweeps=ns
   if isnothing(ref);ref=v;else;@assert v==ref;end
  end
  times[workers]=median(samples)
 end
 path=policy(ref); cost,expanded=astar();@assert cost==length(path)-1==ref[idx(1,1,0)]
 @printf("cost=%d sweeps=%d finite_states=%d value_checksum=%d astar_expanded=%d threads=%d\n",cost,sweeps,count(<(INF),ref),sum(filter(<(INF),ref)),expanded,Threads.nthreads())
 println("julia_version=",VERSION," logical_cpus=",Sys.CPU_THREADS)
 println("values=",join(ref,','))
 for k in sort(collect(keys(times)));@printf("workers=%d seconds=%.9f speedup=%.6f\n",k,times[k],times[1]/times[k]);end
 return (cost=cost,sweeps=sweeps,checksum=sum(filter(<(INF),ref)),times=times,path=path)
end
main()
