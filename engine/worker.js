const fs=require("node:fs");
const path=require("node:path");
const {build}=require("./core.js");
const read=name=>JSON.parse(fs.readFileSync(path.join(__dirname,"../data",name),"utf8"));
const analyze=build(read("playbooks.json"),read("model.json"));
const input=JSON.parse(fs.readFileSync(0,"utf8"));
process.stdout.write(JSON.stringify(analyze(input.headline,input.variation)));
