"use client";
import { useEffect, useState } from "react";
const api = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const views = ["Predictor", "Cell features", "Benchmarks", "Uncertainty"];
type Sample = {
  cell_id: string;
  cutoff_k: number;
  features: Record<string, number>;
};
type Row = Record<string, unknown>;
type Point = {
  cycle: number;
  soh_low: number;
  soh_high: number;
  soh_median: number;
};
type Prediction = {
  predicted_rul_cycles: number;
  interval_low_cycles: number;
  interval_high_cycles: number;
  trajectory: Point[];
  top_contributions: Row[];
};
async function read(path: string, options?: RequestInit) {
  const response = await fetch(api + path, options);
  const body = await response.json();
  if (!response.ok)
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "Check the sample and coverage.",
    );
  return body;
}
function Table({ rows }: { rows: Row[] }) {
  if (!rows?.length) return <p>No results available.</p>;
  const keys = Object.keys(rows[0]);
  return (
    <table>
      <thead>
        <tr>
          {keys.map((k) => (
            <th key={k}>{k.replaceAll("_", " ")}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row, i) => (
          <tr key={i}>
            {keys.map((k) => (
              <td key={k}>
                {typeof row[k] === "number"
                  ? Number(row[k].toFixed(4))
                  : JSON.stringify(row[k] ?? "—")}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
function Fan({ points }: { points: Point[] }) {
  const end = points.at(-1)!.cycle;
  const line = (key: "soh_low" | "soh_high" | "soh_median", data = points) =>
    data
      .map((p) =>
        [55 + (700 * p.cycle) / end, 20 + 400 * (1 - p[key])].join(","),
      )
      .join(" ");
  return (
    <svg
      viewBox="0 0 800 305"
      role="img"
      aria-label="Illustrative state of health by cycle"
    >
      {[1, 0.8, 0.6, 0.4].map((v) => (
        <g key={v}>
          <text x="0" y={25 + 400 * (1 - v)}>
            {Math.round(v * 100)}%
          </text>
          <path d={"M55 " + (20 + 400 * (1 - v)) + "h700"} stroke="#dde6e2" />
        </g>
      ))}
      <polygon
        fill="#a5e6cc"
        points={line("soh_high") + " " + line("soh_low", [...points].reverse())}
      />
      <polyline
        fill="none"
        stroke="#006750"
        strokeWidth="3"
        points={line("soh_median")}
      />
      <text x="55" y="292">
        Cycle 1
      </text>
      <text x="755" y="292" textAnchor="end">
        Cycle {end}
      </text>
    </svg>
  );
}
type Diagnostics = {soh:number[],knee:number,eol:number,sensitivity:number[],attention:number[],delta_q:number[][]};
function Trend({title,values,caption}:{title:string,values:number[],caption:string}){
  if(!values.length)return null;
  const low=Math.min(...values);
  const high=Math.max(...values);
  const points=values.map((v,i)=>[12+574*i/Math.max(1,values.length-1),118-102*(v-low)/Math.max(high-low,1e-9)].join(",")).join(" ");
  return <article>
    <h2>{title}</h2>
    <svg viewBox="0 0 600 140" aria-label={title} role="img">
     <polygon points={"12,122 "+points+" 586,122"} fill="#ddf5ec"/>
     <polyline points={points} stroke="#076457" strokeWidth="2.5" fill="none"/>
    </svg>
    <small>{caption} · Range {low.toPrecision(3)} to {high.toPrecision(3)}</small>
  </article>
}
function NeuralPanel({sample}:{sample:Sample}){
 const [data,setData]=useState<Diagnostics>();
 useEffect(()=>{
   let current=true;
   setData(undefined);
   read("/cells/"+encodeURIComponent(sample.cell_id)+"/diagnostics/"+sample.cutoff_k).then(d=>{if(current&&d.soh)setData(d)}).catch(()=>{if(current)setData(undefined)});
   return ()=>{current=false};
 },[sample]);
 if(!data)return null;
 return <div>
  <h2>Transformer estimate</h2>
  <p>Predicted knee at cycle {Math.round(data.knee)} · End of life at cycle {Math.round(data.eol)} · Seed 42</p>
  <Trend title="Predicted state of health" values={data.soh} caption="Fraction of nominal capacity across the predicted lifetime"/>
  {data.delta_q.length>0&&<Trend title="Discharge capacity change" values={data.delta_q.map(row=>row[1])} caption={"Cycle "+sample.cutoff_k+" minus cycle 10, in Ah over "+data.delta_q[0][0]+"–"+data.delta_q.at(-1)![0]+" V"}/>}
  <Trend title="Attention by cycle" values={data.attention} caption="Final layer attention averaged across heads, first to last observed cycle"/>
  <Trend title="Sensitivity by cycle" values={data.sensitivity} caption="Normalized magnitude of the lifetime gradient with respect to each discharge curve"/>
 </div>
}
export default function Page() {
  const [view, show] = useState(0),
    [samples, setSamples] = useState<Sample[]>([]),
    [index, select] = useState(0);
  const [bench, setBench] = useState<{
    results: Row[];
    transfer: Row[];
    ablations: Row[];
    interval_audit: Row[];
    published_split: Row[];
    ensemble: Row[];
    statistical_tests: Row[];
    uq_summary: Row[];
  }>();
  const [prediction, setPrediction] = useState<Prediction>(),
    [error, fail] = useState(""),
    [coverage, setCoverage] = useState(0.9);
  const sample = samples[index];
  const cutoffs = samples
    .filter((s) => s.cell_id === sample?.cell_id)
    .map((s) => s.cutoff_k)
    .sort((a, b) => a - b);
  useEffect(() => {
    Promise.all([read("/cells/samples"), read("/benchmarks")])
      .then(([cells, b]) => {
        setSamples(cells.samples);
        setBench(b);
      })
      .catch(() =>
        fail(
          "Cannot reach Drona. Check the FastAPI service and artifact directory.",
        ),
      );
  }, []);
  useEffect(() => {
    if (!sample) return;
    let active = true;
    fail("");
    setPrediction(undefined);
    read("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...sample, nominal_coverage: coverage }),
    })
      .then((p) => {
        if (active) setPrediction(p);
      })
      .catch((e) => {
        if (active) fail(e.message);
      });
    return () => {
      active = false;
    };
  }, [sample, coverage]);
  return (
    <main>
      <header>
        <strong>DRONA</strong>
        <span>Battery life research / MATR</span>
      </header>
      <h1>
        {
          [
            "Remaining useful life",
            "Electrochemical features",
            "Model performance",
            "Coverage audit",
          ][view]
        }
      </h1>
      <nav>
        {views.map((v, i) => (
          <button key={v} aria-pressed={i === view} onClick={() => show(i)}>
            {v}
          </button>
        ))}
      </nav>
      <section>
        {error && <p role="alert">{error}</p>}
        {view < 2 &&
          (!sample ? (
            <p>
              {!error &&
                (bench
                  ? "Run the benchmark notebook and load its artifacts to explore cells."
                  : "Loading cells…")}
            </p>
          ) : (
            <div className="controls">
              <label>
                Cell{" "}
                <select value={index} onChange={(e) => select(+e.target.value)}>
                  {samples.map(
                    (s, i) =>
                      s.cutoff_k === sample.cutoff_k && (
                        <option value={i} key={i}>
                          {s.cell_id}
                        </option>
                      ),
                  )}
                </select>
              </label>
              <label>
                Observed cycles · {sample.cutoff_k}{" "}
                <input
                  type="range"
                  min={0}
                  max={cutoffs.length - 1}
                  step={1}
                  value={cutoffs.indexOf(sample.cutoff_k)}
                  onChange={(e) =>
                    select(
                      samples.findIndex(
                        (s) =>
                          s.cell_id === sample.cell_id &&
                          s.cutoff_k === cutoffs[+e.target.value],
                      ),
                    )
                  }
                />
              </label>
              <label>
                Coverage{" "}
                <select
                  value={coverage}
                  onChange={(e) => setCoverage(+e.target.value)}
                >
                  {[0.8, 0.9, 0.95].map((c) => (
                    <option value={c} key={c}>
                      {100 * c}%
                    </option>
                  ))}
                </select>
              </label>
            </div>
          ))}
        {view === 0 && prediction && (
          <>
            <h2>{prediction.predicted_rul_cycles} cycles remaining</h2>
            <p>
              Estimated end of life between {prediction.interval_low_cycles} and{" "}
              {prediction.interval_high_cycles} cycles
            </p>
            {sample?.cutoff_k===100 && coverage===0.9 && <p className="caution">The 90% interval covered 24 of 43 cells in the primary batch. Treat these estimates as exploratory.</p>}
            <Fan points={prediction.trajectory} />
            <small>
              The chart illustrates an assumed fade shape using the lifetime
              interval. SOH bands are illustrative.
            </small>
          </>
        )}
        {view === 1 && sample && (
          <>
            <NeuralPanel sample={sample}/><h2>What moved the prediction?</h2>
            <p>Ridge contributions use log₁₀ lifetime. Positive values extend the estimate relative to the training mean.</p>
            <Table rows={prediction?.top_contributions || []} />
            <h2>Measured inputs</h2>
            <Table
              rows={Object.entries(sample.features).map(([feature, value]) => ({
                feature,
                value,
              }))}
            />
          </>
        )}
        {view === 2 && (
          <>
            <h2>Batch holdout</h2>
            <p>41 training cells · 43 primary test cells · 40 secondary test cells. Error is measured in cycles.</p>
            <Table rows={bench?.results || []} />
            <h2>Alternating split</h2>
            <Table rows={bench?.published_split || []} />
            <h2>Feature ablations</h2>
            <Table rows={bench?.ablations || []} />
            {bench?.ensemble?.length ? <><h2>Model comparison at 100 cycles</h2><p>Neural predictions average five seeds. The stack combines Ridge, LightGBM and Gaussian process regression using weights learned on training folds.</p><Table rows={bench.ensemble}/></> : null}
            <h2>Paired tests</h2>
            <Table rows={bench?.statistical_tests || []} />
          </>
        )}
        {view === 3 && <>
            <h2>Coverage on the primary test batch</h2>
            <p>At 90% nominal coverage, 24 of 43 lifetimes fell inside the Ridge interval. Adaptive calibration uses revealed outcomes in cell ID order.</p>
            <Table rows={bench?.uq_summary || []} />
            <h2>Interval width and coverage</h2><Table rows={bench?.interval_audit || []}/>
            <h2>Transfer by dataset</h2><Table rows={bench?.transfer || []}/>
            </>}
      </section>
    </main>
  );
}
