const POLL_INTERVAL_MS = 400;
const GENERATION_TIMEOUT_MS = 10 * 60 * 1000;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const json = await response.json().catch(() => null);
  if (!response.ok || !json) {
    throw new Error(json?.detail || "Could not generate the textured GLB.");
  }
  return json;
}

export async function generateTexturedGlb(payload, signal) {
  const deadline = AbortSignal.timeout(GENERATION_TIMEOUT_MS);
  const options = { signal: AbortSignal.any([signal, deadline]) };
  try {
    const job = await requestJson("/api/generation/texture/jobs", {
      ...options,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    while (true) {
      const status = await requestJson(`/api${job.status_url}`, options);
      if (status.status === "succeeded") return status.result;
      if (status.status === "failed") throw new Error(status.error.detail);
      await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
    }
  } catch (error) {
    if (deadline.aborted) {
      throw new Error("Stopped waiting for this job. Check the export list for the finished GLB.");
    }
    throw error;
  }
}
