/* Shared by the browser and the API worker. No runtime packages or network calls. */
(function(root){
"use strict";
const stop=new Set("a an and are as at be board by company firm for from in into is its new of on or the to with year".split(" "));
function terms(text){
  return (text.toLowerCase().match(/[a-z]+/g)||[]).filter(w=>!stop.has(w)).map(w=>w.length>4?w.replace(/ies$/,"y").replace(/s$/,""):w);
}
function randomStream(text){
  let h=2166136261;
  for(const c of text) h=Math.imul(h^c.codePointAt(0),16777619);
  return ()=>{h=(Math.imul(h,1664525)+1013904223)>>>0;return (h+.5)/4294967296;};
}
function generator(model,cards,index,seed){
  const [family,previous,recent,output,bias]=model.weights, voc=model.vocab;
  const ids=new Map(voc.map((w,i)=>[w,i])), allowed=new Map();
  for(const q of cards[index].questions){
    const tokens=[0,0,...q.toLowerCase().match(/[a-z]+(?:-[a-z]+)*|[?]/g).map(w=>ids.get(w)),1];
    for(let t=2;t<tokens.length;t++){
      const key=(t===2?"start":tokens[2])+":"+tokens.slice(t-2,t).join(",");
      if(!allowed.has(key))allowed.set(key,new Set());
      allowed.get(key).add(tokens[t]);
    }
  }
  const words=[], draw=randomStream(seed);
  let p=0,r=0,frame="start";
  for(let step=0;step<30;step++){
    const hidden=family[index].map((v,j)=>Math.tanh(v+previous[p][j]+recent[r][j]));
    const choices=[...allowed.get(frame+":"+p+","+r)];
    const logits=choices.map(i=>hidden.reduce((s,v,j)=>s+v*output[j][i],bias[i]));
    const peak=Math.max(...logits);
    const weights=logits.map(x=>Math.exp((x-peak)/.9));
    let cut=draw()*weights.reduce((s,v)=>s+v,0), k=0;
    while(k<weights.length-1 && (cut-=weights[k])>0) k++;
    const next=choices[k];
    if(next===1)break;
    if(step===0)frame=next;
    words.push(voc[next]);p=r;r=next;
  }
  const line=words.join(" ").replace(/ \?/g,"?");
  return line.charAt(0).toUpperCase()+line.slice(1);
}
function build(cards,model){
  const docs=cards.flatMap((card,group)=>card.examples.map(text=>({group,terms:new Set(terms(text))})));
  const df=new Map();
  for(const doc of docs) for(const t of doc.terms) df.set(t,(df.get(t)||0)+1);
  const idf=t=>1+Math.log((1+docs.length)/(1+(df.get(t)||0)));
  function rank(text){
    const query=new Set(terms(text)), norm=set=>Math.sqrt([...set].reduce((s,t)=>s+idf(t)**2,0));
    const byGroup=cards.map((card,index)=>({index,score:0,overlap:0}));
    for(const doc of docs){
      const shared=[...doc.terms].filter(t=>query.has(t));
      const score=shared.reduce((s,t)=>s+idf(t)**2,0)/(norm(query)*norm(doc.terms)||1);
      const entry=byGroup[doc.group];
      if(score>entry.score)Object.assign(entry,{score,overlap:shared.length});
    }
    return byGroup.sort((a,b)=>b.score-a.score);
  }
  return function analyze(input,variation=0){
    const headline=input.trim(), matches=rank(headline), top=matches[0], second=matches[1];
    const clauses=headline.split(/\b(?:but|while|although|however|whereas)\b|;/i).map(s=>rank(s)[0]).filter(v=>v.overlap>=2 && v.score>=.28);
    const mixed=new Set(clauses.map(v=>v.index)).size>1 || (second.overlap>=2 && second.score>.32 && top.score-second.score<.10);
    const review=top.overlap<2 || top.score<.24 || mixed;
    const common={headline,model:"OwnAlpha CNLM-20",status:review?"review":"matched",similarity:Number(top.score.toFixed(3))};
    if(review)return {...common,event:"review",label:"Human review",source:null,note:mixed?"The headline points to more than one event. Split it into separate claims before choosing a playbook.":"The reference set gives too little support for an event label.",document:"Original announcement",question:"What does the original announcement explicitly confirm?"};
    const card=cards[top.index];
    return {...common,event:card.id,label:card.title,source:card.source,note:card.note,document:card.document,question:generator(model,cards,top.index,headline+"#"+variation)};
  };
}
root.OwnAlpha={build};
if(typeof module!=="undefined")module.exports=root.OwnAlpha;
})(globalThis);
