const POLL_INTERVAL_MS = 400;
const GENERATION_TIMEOUT_MS = 10 * 60 * 1000;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const json = await response.json().catch(() => null);
  if (!response.ok || !json) {
    throw new Error(json?.detail || "Could not start or check the generation job.");
  }
  return json;
}

export async function generateTexturedGlb(payload, signal) {
  return generateGlb("texture", payload, signal);
}

export async function generateGlb(mode, payload, signal) {
  const deadline = AbortSignal.timeout(GENERATION_TIMEOUT_MS);
  const options = { signal: AbortSignal.any([signal, deadline]) };
  let job;
  let finished = false;
  const routingInputs = { native:"native", "text/native":"text", "image/hybrid":"image" };
  const input = routingInputs[mode];
  const routed = Boolean(input);
  const cancellable = routed || (mode === "image" && payload.provider === "remote");
  const route = routed ? "router" : mode;
  const { remote_consent: consent, ...parameters } = payload;
  const request = routed ? { [input]: parameters, remote_consent: Boolean(consent) } : payload;
  try {
    job = await requestJson(`/api/generation/${route}/jobs`, {
      signal: cancellable ? AbortSignal.timeout(15000) : options.signal,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    while (true) {
      const status = await requestJson(`/api${job.status_url}`, options);
      if (status.status === "succeeded") {
        finished = true;
        return status.result;
      }
      if (status.status === "failed" || status.status === "cancelled") {
        finished = true;
        throw new Error(status.error?.detail || "Reconstruction cancelled.");
      }
      await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
    }
  } catch (error) {
    if (deadline.aborted) {
      throw new Error("Stopped waiting for this job. Check the export list for the finished GLB.");
    }
    throw error;
  } finally {
    if (cancellable && job?.id && !finished && options.signal.aborted) {
      await requestJson(`/api/generation/${routed ? "router" : "image"}/jobs/${encodeURIComponent(job.id)}`, {
        method: "DELETE", signal: AbortSignal.timeout(5000),
      }).catch(() => {});
    }
  }
}
