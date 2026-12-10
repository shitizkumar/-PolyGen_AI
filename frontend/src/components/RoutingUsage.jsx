import { useEffect, useState } from "react";

const currency = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR" });
const money = paise => currency.format(paise / 100);

export default function RoutingUsage({ result, busy }) {
  const [usage, setUsage] = useState(null);

  useEffect(() => {
    if (busy) return;
    const controller = new AbortController();
    fetch("/api/generation/router/usage", { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then(setUsage)
      .catch(() => { if (!controller.signal.aborted) setUsage(null); });
    return () => controller.abort();
  }, [result,busy]);

  return <section className="routing-usage" aria-label="Generation routing and usage">
    <h2>Generation routing and usage</h2>
    {result?.engine && <p>Selected engine <strong>{result.engine}</strong>. {result.decision}.
      {result.cache_hit ? " Cache hit." : ""}
      {typeof result.route_confidence === "number" ? ` Fit confidence ${(100 * result.route_confidence).toFixed(0)}%.` : ""}</p>}
    {usage ? <>
      <p>Offline by default. {usage.month} UTC</p>
      <dl>
        <div><dt>Remote API requests</dt><dd>{usage.api_calls}</dd></div>
        <div><dt>Remote inference attempts</dt><dd>{usage.remote_attempts}</dd></div>
        <div><dt>Budget charged</dt><dd>{money(usage.spent_paise)} / {money(usage.budget_paise)}</dd></div>
        <div><dt>Reserved</dt><dd>{money(usage.reserved_paise)}</dd></div>
        <div><dt>Your cache hits</dt><dd>{usage.engines.reduce((total, row) => total+(row.hits || 0),0)}</dd></div>
        <div><dt>Your estimated savings</dt><dd>{money(usage.estimated_savings_paise)}</dd></div>
      </dl>
      <p>Savings compare successful jobs without a remote dispatch with one configured remote attempt per job.</p>
      {usage.engines.length > 0 && <table>
        <thead><tr><th>Engine</th><th>Outcome</th><th>Requests</th><th>Cache hits</th><th>Duplicates joined</th></tr></thead>
        <tbody>{usage.engines.map(row => <tr key={`${row.engine}-${row.outcome}`}>
          <th scope="row">{row.engine}</th><td>{row.outcome || "Pending"}</td><td>{row.count}</td>
          <td>{row.hits || 0}</td><td>{row.duplicates || 0}</td>
        </tr>)}</tbody>
      </table>}
    </> : <p>Usage is unavailable.</p>}
  </section>;
}
