// Offline sweep of the whole-query gate (D223): reads the per-question lines printed by `measure_relevance` (new format "cov best C z best Z",
// or the older "cov best C answer A | cos top T z Z") from a log file: node tools/search-gate.js <log>. Negative result: see the n3 decision draft.
const fs=require("fs");
const rows=fs.readFileSync(process.argv[2],"utf8").split("\n").filter(l=>/^(R|U) /.test(l)).map(l=>{
 const m=l.match(/^(R|U) +([^ ]+) +([^ ]+) +(.*?) +cov best ([0-9.]+)(?: answer [0-9.-]+ [|] cos top [0-9.]+)? +z(?: best)? ([0-9.-]+)/);
 return m&&{rel:m[1]==="R",corpus:m[2],model:m[3].replace(/[.]gguf|-Q8_0|-q8_0/g,""),q:m[4].trim(),cov:+m[5],z:+m[6]};}).filter(Boolean);
console.log("rows",rows.length);
const models=[...new Set(rows.map(r=>r.model))];
const f=a=>a.toFixed(2);
for(const m of models){
 const rs=rows.filter(r=>r.model===m);
 console.log("\n== "+m+": best-z range related "+f(Math.min(...rs.filter(r=>r.rel).map(r=>r.z)))+".."+f(Math.max(...rs.filter(r=>r.rel).map(r=>r.z)))+" unrelated "+f(Math.min(...rs.filter(r=>!r.rel).map(r=>r.z)))+".."+f(Math.max(...rs.filter(r=>!r.rel).map(r=>r.z)))
  +"; best-cov related "+f(Math.min(...rs.filter(r=>r.rel).map(r=>r.cov)))+".."+f(Math.max(...rs.filter(r=>r.rel).map(r=>r.cov)))+" unrelated "+f(Math.min(...rs.filter(r=>!r.rel).map(r=>r.cov)))+".."+f(Math.max(...rs.filter(r=>!r.rel).map(r=>r.cov))));
 console.log("gate = (best z >= Z) OR (best cov >= C); related passing / unrelated blocked");
 for(const Z of [1.5,2,2.5,3,99]) for(const C of [0.2,0.25,0.3,0.4,0.5,99]){
  const pass=r=>r.z>=Z||r.cov>=C;
  const rp=rs.filter(r=>r.rel&&pass(r)).length, ub=rs.filter(r=>!r.rel&&!pass(r)).length;
  console.log(`Z ${Z==99?"off":Z} C ${C==99?"off":C}: related pass ${rp}/16, unrelated blocked ${ub}/16`);
 }
}
// words only (model-independent): first model
const rs=rows.filter(r=>r.model===models[0]);
console.log("\n== words only: gate = best cov >= C");
for(const C of [0.1,0.15,0.2,0.25,0.3,0.35,0.4]){console.log(`C ${C}: related pass ${rs.filter(r=>r.rel&&r.cov>=C).length}/16, unrelated blocked ${rs.filter(r=>!r.rel&&r.cov<C).length}/16`);}
console.log("\nrelated with lowest best-cov:");rs.filter(r=>r.rel).sort((a,b)=>a.cov-b.cov).slice(0,5).forEach(r=>console.log(r.corpus,f(r.cov),r.q.slice(0,60)));
console.log("unrelated with highest best-cov:");rs.filter(r=>!r.rel).sort((a,b)=>b.cov-a.cov).slice(0,5).forEach(r=>console.log(r.corpus,f(r.cov),r.q.slice(0,60)));
for(const m of models){const x=rows.filter(r=>r.model===m);console.log("\n"+m+" lowest-z related:");x.filter(r=>r.rel).sort((a,b)=>a.z-b.z).slice(0,4).forEach(r=>console.log(" ",r.corpus,"z",f(r.z),"cov",f(r.cov),r.q.slice(0,50)));console.log(m+" highest-z unrelated:");x.filter(r=>!r.rel).sort((a,b)=>b.z-a.z).slice(0,4).forEach(r=>console.log(" ",r.corpus,"z",f(r.z),"cov",f(r.cov),r.q.slice(0,50)));}
console.log("\nPyTorch (near-topic unrelated) per model: z,cov and gate Z2.5/C0.25 and Z2.5/C0.2 verdict");
for(const r of rows.filter(r=>/PyTorch/.test(r.q))) console.log(r.model.slice(0,14),r.corpus,"z",f(r.z),"cov",f(r.cov),"| 2.5/0.25:",(r.z>=2.5||r.cov>=0.25)?"gets docs":"blocked","| 2.5/0.2:",(r.z>=2.5||r.cov>=0.2)?"gets docs":"blocked");
