const fs=require("node:fs");
const path=require("node:path");
const read=n=>JSON.parse(fs.readFileSync(path.join(__dirname,"data",n),"utf8"));
const cards=read("playbooks.json"), model=read("model.json");
const infer=require("./engine/core.js").build(cards,model);
const rows=read("evaluation.json").map(([expected,headline])=>({expected,...infer(headline)}));
const matched=rows.filter(r=>r.status==="matched"), correct=rows.filter(r=>r.event===r.expected);
const known=new Set(cards.flatMap(c=>c.questions));
const report={cases:rows.length,correct:correct.length,matched:matched.length,correct_matched:matched.filter(r=>r.event===r.expected).length,
  review_cases:rows.filter(r=>r.expected==="review").length,correct_reviews:rows.filter(r=>r.expected==="review"&&r.event==="review").length,
  novel_questions:matched.filter(r=>!known.has(r.question)).length,parameters:model.parameters,rows};
process.stdout.write(JSON.stringify(report,null,2));
