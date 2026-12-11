import { useEffect, useRef, useState } from 'react';
import './HW4.css';
const names = {baseline:'Global MLP', fixed:'Fixed fusion', gated:'Scalar gate', concat:'Concatenation', gmlp:'Residual gMLP'};
const percent = n => `${(n*100).toFixed(1)}%`;
async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Unable to process the request.');
  return body;
}
export default function HW4() {
  const [samples,setSamples] = useState([]), [metrics,setMetrics] = useState(null);
  const [sample,setSample] = useState(''), [file,setFile] = useState(null), [url,setUrl] = useState('');
  const [result,setResult] = useState(null), [error,setError] = useState(''), [busy,setBusy] = useState(false);
  const [view,setView] = useState('studio');
  const generation = useRef(0);
  useEffect(() => {
    let active = true;
    Promise.all([request('/api/hw4/samples'),request('/api/hw4/metrics')]).then(([s,m])=>{
      if(active) {setSamples(s);setMetrics(m);}
    }).catch(e=>{if(active)setError(`${e.message} Start the Python backend and reload this page.`);});
    return ()=>{active=false;generation.current++;};
  },[]);
  useEffect(()=>{if(!file){setUrl('');return;}const u=URL.createObjectURL(file);setUrl(u);return()=>URL.revokeObjectURL(u);},[file]);
  function clear(){generation.current++;setResult(null);setError('');setBusy(false);}
  function chooseFile(e){clear();setSample('');const f=e.target.files?.[0];if(f && f.size>5*1024*1024){setFile(null);setError('Choose a WAV smaller than 5 MB.');return;}setFile(f||null);}
  async function predict(){
    const id=++generation.current;setBusy(true);setError('');setResult(null);
    try{
      let data;
      if(file){const form=new FormData();form.append('file',file);data=await request('/api/hw4/predict/upload',{method:'POST',body:form});}
      else data=await request('/api/hw4/predict/sample',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:sample})});
      if(id===generation.current)setResult(data);
    }catch(e){if(id===generation.current)setError(e.message);}
    finally{if(id===generation.current)setBusy(false);}
  }
  const selected=samples.find(s=>s.filename===sample);
  function download(){const u=URL.createObjectURL(new Blob([JSON.stringify({input:file?.name||sample,...result},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='sound-detective-prediction.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
  return <div className="hw4">
    <header className="h4-header"><a className="h4-brand" href="#hw4"><span>◉</span> SOUND DETECTIVE <small>FINAL PROJECT / 04</small></a><nav aria-label="Project navigation"><a href="#hw2">HW2 lab ↗</a><a href="#hw3">HW3 research ↗</a></nav></header>
    <main className="h4-main">
      <section className="h4-hero"><div><div className="h4-eyebrow">URBAN AUDIO INTELLIGENCE</div><h1>Every sound<br/>has a story.</h1><p>Listen to the city. Compare three neural networks.<br/>Explore what they recognize—and where they fail.</p></div><div className="h4-signal" aria-hidden="true">{Array.from({length:35},(_,i)=><i key={i} style={{height:`${18+Math.abs(Math.sin(i*1.7)*Math.cos(i*.22))*115}px`}}/>)}</div></section>
      <div className="h4-tabs" role="tablist" aria-label="Workspace"><button role="tab" aria-selected={view==='studio'} onClick={()=>setView('studio')}>01 / Prediction studio</button><button role="tab" aria-selected={view==='evidence'} onClick={()=>setView('evidence')}>02 / Experiment evidence</button><span>10 CLASSES · 8,732 RECORDINGS · 10 FOLDS</span></div>
      {error&&<div className="h4-error" role="alert">{error}</div>}
      {view==='studio'?<>
        <section className="h4-input"><div><div className="h4-eyebrow">STEP 01 / CHOOSE YOUR AUDIO</div><h2>Bring a sound into focus.</h2><p>Upload a WAV or select a held-out UrbanSound8K example. All three models analyze the same recording.</p><label className="h4-upload">↑ Upload WAV<input aria-label="Upload WAV" type="file" accept=".wav,audio/wav" onChange={chooseFile}/></label><small>Mono / stereo · 0.02–10 seconds · up to 5 MB<br/>The model uses the first 5 seconds; short clips are padded.</small></div><div className="h4-source"><label htmlFor="h4-sample">Or explore a test recording</label><select id="h4-sample" value={sample} onChange={e=>{clear();setFile(null);setSample(e.target.value);}}><option value="">Choose a held-out example</option>{samples.map(s=><option key={s.filename} value={s.filename} disabled={!s.available}>{s.label} · {s.case} · {s.filename}{!s.available?' (download dataset first)':''}</option>)}</select>{(file||selected)&&<><p className="h4-filename">{file?.name||sample}</p><audio aria-label="Selected recording" controls src={file?url:`/api/hw4/audio/${encodeURIComponent(sample)}`}/>{selected&&<small>Ground truth: {selected.label} · official fold 1<br/>Source: Freesound {selected.source_id} · UrbanSound8K, CC BY-NC 3.0</small>}</>}<button className="h4-primary" disabled={busy||(!file&&!sample)} onClick={predict}>{busy?'Analyzing audio…':'Compare models →'}</button></div></section>
        {result?<section aria-live="polite"><div className="h4-section-title"><div><div className="h4-eyebrow">STEP 02 / INSPECT THE PREDICTIONS</div><h2>One recording. Three perspectives.</h2></div><button className="h4-secondary" onClick={download}>Export results ↓</button></div><div className="h4-wave" aria-label={`Waveform, ${result.duration.toFixed(2)} seconds`}>{result.waveform.map((p,i)=><i key={i} style={{height:`${Math.max(2,p*80)}px`}}/>)}</div><p className="h4-caption">{result.split} · {result.duration.toFixed(2)} s · feature extraction {result.feature_ms.toFixed(0)} ms</p><div className="h4-predictions">{result.predictions.map(p=><article className={`h4-card ${p.model==='gmlp'?'h4-final':''}`} key={p.model}><div className="h4-eyebrow">{p.model==='gmlp'?'HW4 / EXPERIMENTAL':p.model==='fixed'?'BEST HW3 RESULT':'REFERENCE MODEL'}</div><h3>{names[p.model]}</h3><h2>{p.label}</h2>{selected&&<span className={p.predicted===selected.actual?'h4-correct':'h4-wrong'}>{p.predicted===selected.actual?'Matches ground truth':'Does not match ground truth'}</span>}<div className="h4-bars">{result.labels.map((label,i)=>({label,p:p.probabilities[i]})).sort((a,b)=>b.p-a.p).map(x=><div className="h4-bar" key={x.label}><div><span>{x.label}</span><b>{percent(x.p)}</b></div><div className="h4-track"><i style={{width:percent(x.p)}}/></div></div>)}</div><small>Forward pass: {p.inference_ms.toFixed(1)} ms, CPU</small></article>)}</div><p className="h4-note">{result.note} {result.duration>5?'This recording was cropped to its first 5 seconds.':''}</p></section>:<section className="h4-empty"><span>◎</span><h3>Ready when you are.</h3><p>Choose audio above to see class scores, model differences and a waveform.</p></section>}
      </>:<Evidence metrics={metrics}/>}
      <footer className="h4-footer"><span>SOUND DETECTIVE / DS7400</span><span>Built to listen. Designed to be questioned.</span><a href="https://arxiv.org/abs/2105.08050" target="_blank" rel="noreferrer">gMLP reference ↗</a></footer>
    </main></div>;
}
function Evidence({metrics:m}){
  if(!m)return <p>Evaluation is loading. Start the backend if this message persists.</p>;
  return <section><div className="h4-section-title"><div><div className="h4-eyebrow">CONTROLLED DATA / HONEST COMPARISONS</div><h2>Evidence behind the predictions.</h2></div></div><div className="h4-stat-grid"><div><b>8,732</b><span>out-of-fold predictions per model</span></div><div><b>10</b><span>source-isolated outer folds</span></div><div><b>{percent(m.models.gmlp.accuracy_mean)}</b><span>gMLP mean fold accuracy</span></div><div><b>{m.models.gmlp.f1_mean.toFixed(3)}</b><span>gMLP mean macro F1</span></div></div><div className="h4-table-wrap"><table><caption>Every model uses the same test recordings. Mean ± sample SD across folds.</caption><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Parameters</th></tr></thead><tbody>{Object.entries(m.models).map(([k,v])=><tr key={k}><td>{names[k]}</td><td>{percent(v.accuracy_mean)} ± {(v.accuracy_sd*100).toFixed(2)} pp</td><td>{v.f1_mean.toFixed(4)}</td><td>{v.parameters.toLocaleString()}</td></tr>)}</tbody></table></div><p className="h4-note">{m.protocol}</p><div className="h4-evidence-grid"><article className="h4-card"><h3>Accuracy by held-out fold</h3><div className="h4-fold-legend">Gray: global MLP · Teal: fixed fusion · Orange: gMLP</div><div className="h4-fold-chart">{Array.from({length:10},(_,i)=><div key={i}><div>{['baseline','fixed','gmlp'].map(k=><i title={`${names[k]}, fold ${i+1}: ${percent(m.models[k].folds[i])}`} key={k} className={k} style={{height:`${m.models[k].folds[i]*150}px`}}/>)}</div><span>{i+1}</span></div>)}</div><small>Vertical scale: 0–100%; hover bars for exact scores.</small></article><article className="h4-card"><h3>What changed in HW4?</h3><p>Five 168-dimensional tokens → shared 64-dimensional projection → two residual gMLP blocks → normalization and mean pooling → ten sound classes.</p><p>The spatial gating unit multiplies channel features by a learned mixture of tokens. It replaces HW3’s single sigmoid routing decision with richer token interactions.</p><p>This is a system comparison: optimizer, capacity and epoch budget also changed. Improvements cannot be attributed to architecture alone.</p></article></div><div className="h4-section-title"><h2>Where the model struggles.</h2></div><div className="h4-table-wrap"><table><caption>gMLP recall by class from all out-of-fold predictions</caption><thead><tr><th>Sound class</th><th>Recall</th><th>Correct / total</th></tr></thead><tbody>{m.classes.map(c=><tr key={c.label}><td>{c.label}</td><td>{percent(c.recall)}</td><td>{c.correct} / {c.total}</td></tr>)}</tbody></table></div><p className="h4-note">{m.failure_analysis}</p><div className="h4-card"><h3>Reading these results</h3><p>Accuracy measures the share of correct predictions. Macro F1 gives each class equal weight by averaging class-level precision/recall tradeoffs. Recall measures the fraction of a class correctly identified.</p><p>Each test fold stays untouched during training. Its following fold supplies validation; the other eight supply training, after shared recording sources are removed. Feature scaling uses only the training partition. Fold 1 was selected in advance for live inference; the headline metrics average all ten separate checkpoints.</p><p>These folds share training data, and there is one seed per fold. Their standard deviation is descriptive, not a confidence interval. The dataset is closed-set urban audio; arbitrary sounds, mixtures and recording shifts can fail.</p></div></section>;
}
