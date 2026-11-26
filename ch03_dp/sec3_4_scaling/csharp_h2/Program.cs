// Measured double-buffered Bellman sweeps on periodic Cartesian grids (C# port of scaling.py).
//
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24).
// Protocol otherwise identical to the host-1 benchmark.
//
// Run `dotnet run -c Release -- <workers>`: one invocation measures ONE worker count (the driver
// loops workers over 1, 2, 4, 8, 12, 16, 20, 24) and appends three rows (dimension 2, 3, 4) to
// scaling_csharp_h2.csv in the sec3_4_scaling/results folder, resolved by walking up from the
// binary location. Delete the CSV before a fresh run. Cross-worker array equality is verified by
// the driver through the checksum column: the sequential checksum is a deterministic function of
// the bit-identical final array.
//
// Bit-exactness with the Python/Julia ports: initial value (double)i/n by IEEE division of exact
// integers; per node best = old[i] + 0.01, then min with the (shifted-1) and (shifted+1)
// neighbours + 0.01; wrap shift delta*(1-grid) multiplied by the stride. The checksum column uses
// a sequential left-to-right sum, so its last bits may differ from the Python pairwise-sum column
// (and the decimal digits of median_seconds differ by clock); the ARRAY equality across the
// repetitions is the invariant and is asserted here with double.Equals semantics.
using System.Diagnostics;
using System.Globalization;

class Program {
 const int Grid=24,Iterations=20,Reps=3;
 static readonly int[] Dims={2,3,4};
 static readonly int[] WorkerGrid={1,2,4,8,12,16,20,24};

 static void Sweep(double[] newv,double[] oldv,int grid,int stride,int lo,int hi) { // lo inclusive, hi exclusive; 0-based
  for(int i0=lo;i0<hi;i0++){ // node order matters for bit-exactness: self, then the two neighbours
   int coord=(i0/stride)%grid;
   double best=oldv[i0]+.01;
   int down=coord-1<0 ? (grid-1)*stride : -stride; // delta=-1 wrapped: delta*(1-grid)
   best=Math.Min(best,oldv[i0+down]+.01);
   int up=coord+1>=grid ? (1-grid)*stride : stride; // delta=+1 wrapped: delta*(1-grid)
   best=Math.Min(best,oldv[i0+up]+.01);
   newv[i0]=best;
  }
 }

 static (double seconds,double[] final) Benchmark(int dim,int workers) {
  int n=1; for(int d=0;d<dim;d++) n*=Grid; // Grid^dim, 331776 at most
  var old=new double[n];
  for(int i=0;i<n;i++) old[i]=(double)i/(double)n; // IEEE division of exact integers
  var newv=new double[n];
  var chunks=new (int lo,int hi)[workers]; // same chunk convention as the NumPy kernel
  for(int i=0;i<workers;i++) chunks[i]=(n*i/workers,n*(i+1)/workers);
  var sw=Stopwatch.StartNew();
  for(int k=0;k<Iterations;k++){
   int stride=1; for(int d=0;d<k%dim;d++) stride*=Grid; // Grid^(k mod dim), integer arithmetic
   int st=stride;
   Parallel.For(0,chunks.Length,new ParallelOptions{MaxDegreeOfParallelism=workers},c=>{var(lo,hi)=chunks[c];Sweep(newv,old,Grid,st,lo,hi);});
   (old,newv)=(newv,old);
  }
  sw.Stop();
  return (sw.Elapsed.TotalSeconds,old);
 }

 static bool BitsSame(double[] a,double[] b){ // double.Equals: distinguishes -0.0, NaN-consistent
  if(a.Length!=b.Length) return false;
  for(int i=0;i<a.Length;i++) if(!a[i].Equals(b[i])) return false;
  return true;
 }

 static double SeqSum(double[] v){ double s=0; for(int i=0;i<v.Length;i++) s+=v[i]; return s; } // sequential left-to-right sum

 static string ResultsDir(){ // walk up from the binary location to the sec3_4_scaling folder
  var dir=new DirectoryInfo(AppContext.BaseDirectory);
  for(int i=0;i<8 && dir!=null;i++,dir=dir.Parent) if(dir.Name=="sec3_4_scaling") return Path.Combine(dir.FullName,"results");
  return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory,"..","..","..","..","results"));
 }

 static void Main(string[] args){
  CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
  int workers=args.Length>0?int.Parse(args[0],CultureInfo.InvariantCulture):1;
  if(Array.IndexOf(WorkerGrid,workers)<0) throw new Exception($"workers must be one of {string.Join(' ',WorkerGrid)}, got {workers}");
  string dest=ResultsDir(); Directory.CreateDirectory(dest); string csv=Path.Combine(dest,"scaling_csharp_h2.csv");
  bool needHeader=!File.Exists(csv)||new FileInfo(csv).Length==0;
  using(var w=File.AppendText(csv)){
   if(needHeader) w.WriteLine("dimension,nodes_per_axis,states,workers,median_seconds,checksum,two_array_bytes");
   foreach(int dim in Dims){
    var runs=new (double seconds,double[] final)[Reps];
    for(int r=0;r<Reps;r++) runs[r]=Benchmark(dim,workers);
    var times=new double[Reps]; for(int r=0;r<Reps;r++) times[r]=runs[r].seconds; Array.Sort(times); // median of three repetitions
    var baseline=runs[0].final;
    foreach(var run in runs) if(!BitsSame(run.final,baseline)) throw new Exception($"arrays of repetitions differ at dim={dim} workers={workers}");
    int states=1; for(int d=0;d<dim;d++) states*=Grid;
    var row=new object[]{dim,Grid,states,workers,times[1],SeqSum(baseline),16*states};
    w.WriteLine(string.Join(',',row)); Console.WriteLine(string.Join(',',row));
   }
  }
  Console.WriteLine(csv);
 }
}
