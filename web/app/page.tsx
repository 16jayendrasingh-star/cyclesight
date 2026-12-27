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
  predicted_eol_cycles: number;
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
  const keys = Array.from(new Set(rows.flatMap(Object.keys)));
  return (
    <div className="table-frame"><table>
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
                  ? row[k] !== 0 && Math.abs(row[k]) < 0.0001 ? row[k].toExponential(2) : Number(row[k].toFixed(4))
                  : String(row[k] ?? "—")}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table></div>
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
type Diagnostics = {soh:number[],knee:number,eol:number,sensitivity:number[],shap?:Row[],voltage_sensitivity?:number[][],attention:number[],delta_q:number[][]};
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
function DischargeMap({grid}:{grid:number[][]}) {
  const [point, setPoint] = useState<[number,number]>([0,0]);
  const [cycle,bin]=point;
  const value=grid[cycle]?.[bin] ?? 0;
  return <article className="discharge-map">
    <h2>Which cycles and voltages affect the estimate?</h2>
    <p>Darker squares show a stronger response to small changes in discharge capacity. Values are relative to the largest gradient in this sample.</p>
    <svg role="img" aria-label="Discharge sensitivity by observed cycle and voltage" viewBox="0 0 600 222">
      {grid.map((values,x)=>values.map((v,y)=>
        <rect key={x+"-"+y} x={57+532*x/grid.length} y={12+(39-y)*4.5}
          width={532/grid.length+0.1} height={4.6}
          fill="#065f53" fillOpacity={0.04+0.96*v/255}
          onPointerEnter={()=>setPoint([x,y])}/>))}
      <g fontSize="13" fill="currentColor">
        <text x="4" y="23">3.6 V</text><text x="4" y="191">2.0 V</text>
        <text x="57" y="211">Cycle 1</text>
        <text x="589" textAnchor="end" y="211">Cycle {grid.length}</text>
      </g>
    </svg>
    <div className="controls">
      <label>
        Cycle {cycle + 1}
        <input type="range" min={1} max={grid.length} value={cycle + 1}
          onChange={e => setPoint([Number(e.target.value) - 1, bin])} />
      </label>
      <label>
        Voltage bin {bin + 1}
        <input type="range" min={1} max={grid[cycle].length} value={bin + 1}
          onChange={e => setPoint([cycle, Number(e.target.value) - 1])} />
      </label>
    </div>
    <small aria-live="polite">Cycle {cycle+1} · {(2+bin*0.04).toFixed(2)}–{(2+(bin+1)*0.04).toFixed(2)} V · {(100*value/255).toFixed(1)}% of peak sensitivity</small>
  </article>
}
function NeuralPanel({sample}:{sample:Sample}){
 const [data,setData]=useState<Diagnostics | null>();
 useEffect(()=>{
   let current=true;
   setData(undefined);
   read("/cells/"+encodeURIComponent(sample.cell_id)+"/diagnostics/"+sample.cutoff_k).then(d=>{if(current)setData(d.soh ? d : null)}).catch(()=>{if(current)setData(null)});
   return ()=>{current=false};
 },[sample]);
 if(data === undefined) return <p role="status">Loading transformer diagnostics…</p>;
 if(data === null) return <p role="status">Transformer diagnostics are unavailable for this cell and cutoff.</p>;
 return <div>
  {data.shap?.length ? <>
    <h2>Ridge Shapley values</h2>
    <p>Six largest effects in log₁₀ cycles relative to the training median features. The chart below uses a separate transformer checkpoint.</p>
    <Table rows={data.shap}/>
  </> : null}
  <h2>Transformer estimate</h2>
  <p>Predicted knee at cycle {Math.round(data.knee)} · End of life at cycle {Math.round(data.eol)} · Seed 42</p>
  <Trend title="Predicted state of health" values={data.soh} caption="Fraction of nominal capacity across the predicted lifetime"/>
  {data.delta_q?.length>0&&<Trend title="Discharge capacity change" values={data.delta_q.map(row=>row[1])} caption={"Cycle "+sample.cutoff_k+" minus cycle 10, in Ah over "+data.delta_q[0][0]+"–"+data.delta_q.at(-1)![0]+" V"}/>}
  {data.voltage_sensitivity && <DischargeMap key={sample.cell_id+":"+sample.cutoff_k} grid={data.voltage_sensitivity}/>}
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
    serving_audit: {cutoff:number; nominal:number; covered:number; n:number; mean_width:number}[];
    domain_intervals: Row[];
    paired_tests: Row[];
    feature_groups: Row[];
    seed_metrics: Row[];
    trajectory_summary: Row[];
    label_summary: Row[];
    support_study: Row[];
    lodo: Row[];
    published_split: Row[];
    ensemble: Row[];
    statistical_tests: Row[];
    uq_summary: Row[];
  }>();
  const [prediction, setPrediction] = useState<Prediction>(),
    [error, fail] = useState(""),
    [coverage, setCoverage] = useState(0.9);
  const sample = samples[index];
  const measured = bench?.serving_audit?.find(row => row.cutoff===sample?.cutoff_k && row.nominal===coverage);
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
          "Cannot reach CycleSight. Check the FastAPI service and artifact directory.",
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
        <strong>CYCLESIGHT</strong>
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
        {view < 2 && sample && !prediction && !error && (
          <p role="status">Estimating lifetime…</p>
        )}
        {view === 0 && prediction && (
          <>
            {prediction.predicted_eol_cycles < sample.cutoff_k ? (
              <div className="caution" role="alert">
                <h2>Lifetime estimate falls below the observed cycles</h2>
                <p>Ridge estimates {prediction.predicted_eol_cycles} total cycles. This cell has already completed {sample.cutoff_k} cycles, so the estimate cannot describe its remaining life.</p>
              </div>
            ) : (
              <h2>{prediction.predicted_rul_cycles} cycles remaining</h2>
            )}
            <p>
              {Math.round(coverage * 100)}% nominal lifetime interval from {prediction.interval_low_cycles} to{" "}
              {prediction.interval_high_cycles} cycles
            </p>
            {measured && <p className="caution">
              At {sample.cutoff_k} cycles, this {Math.round(100*coverage)}% interval covered {measured.covered} of {measured.n} primary cells ({(100*measured.covered/measured.n).toFixed(1)}%). Mean width was {Math.round(measured.mean_width)} cycles.
            </p>}
            {prediction.predicted_eol_cycles >= sample.cutoff_k && (
              <>
                <Fan points={prediction.trajectory} />
                <small>
                  The chart illustrates an assumed fade shape using the lifetime
                  interval. SOH bands are illustrative.
                </small>
              </>
            )}
          </>
        )}
        {view === 1 && sample && (
          <>
            <NeuralPanel sample={sample}/><h2>What moved the prediction?</h2>
            <p>Ridge contributions use log₁₀ lifetime. Positive values extend the estimate relative to the training mean.</p>
            {prediction && <Table rows={prediction.top_contributions} />}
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
            <h2>Feature groups</h2>
            <p>Ridge RMSE in cycles after removing each feature group. Lower values indicate smaller errors.</p>
            <Table rows={bench?.feature_groups || []}/>
            <h2>Neural performance across seeds</h2>
            <p>Mean and sample standard deviation over five runs at 100 cycles.</p>
            <Table rows={(bench?.seed_metrics || []).map(({model,split,rmse_mean,rmse_sd,mae_mean,mae_sd})=>({model,split,rmse_mean,rmse_sd,mae_mean,mae_sd}))}/>
            <h2>Health and knee predictions</h2>
            <p>Health error uses fractions of initial capacity at 64 points along the observed lifetime. Knee error is in cycles.</p>
            <Table rows={bench?.trajectory_summary || []}/>
            {bench?.label_summary?.length ? <><h2>Limited lifetime labels</h2><p>Scratch and masked pretraining share the same labeled cells within each seed. Both test batches stay hidden during training.</p><Table rows={bench.label_summary}/></> : null}
            <h2>Paired comparisons against Ridge</h2>
            <p>Negative changes favor the listed model. Intervals use paired resampling. Holm correction covers both batches.</p>
            <Table rows={bench?.paired_tests || []}/>
            <h2>Baseline tests</h2>
            <Table rows={bench?.statistical_tests || []} />
          </>
        )}
        {view === 3 && <>
            <h2>Coverage on the primary test batch</h2>
            <p>Empirical results for the exported Ridge models. The nominal level is the requested coverage. Each lifetime is evaluated against the displayed bounds.</p>
            <Table rows={bench?.serving_audit || []}/>
            <h2>Original benchmark intervals</h2>
            <Table rows={bench?.uq_summary || []}/>
            <p>Adaptive calibration uses one outcome at a time in cell ID order. CV+ uses one held-out residual per training cell.</p>
            <h2>Interval width and coverage</h2><Table rows={bench?.interval_audit || []}/>
            <h2>90% intervals across datasets</h2>
            <p>Models use shared capacity features. Coverage is a fraction. Width and interval score are in cycles. Only adaptive calibration uses earlier target outcomes, in cell ID order.</p>
            <Table rows={bench?.domain_intervals || []}/>
            <h2>One dataset held out</h2>
            <p>Ridge trains on the first MATR batch and the other available external datasets.</p>
            <Table rows={bench?.lodo || []}/>
            <h2>Fixed test cells across label budgets</h2>
            <p>Within each seed, the test cells stay fixed as target labels are added. Error is in cycles.</p>
            <Table rows={bench?.support_study || []}/>
            <h2>Transfer by dataset</h2><Table rows={bench?.transfer || []}/>
            </>}
      </section>
    </main>
  );
}
