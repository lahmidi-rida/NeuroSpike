export type Job = {
  id: string;
  kind: string;
  status: string;
  config: any;
  result?: any;
  event?: any;
  error?: string;
  created: number;
  updated: number;
};
export const terminal = (status: string) =>
  ["completed", "failed", "cancelled"].includes(status);
export async function api<T = any>(path: string, body?: any): Promise<T> {
  const r = await fetch(
    "/api" + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          ...(body instanceof FormData
            ? { body }
            : {
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
              }),
        },
  );
  if (!r.ok) {
    let message = await r.text();
    try {
      let p = JSON.parse(message);
      message =
        typeof p.detail === "string" ? p.detail : JSON.stringify(p.detail);
    } catch {}
    throw new Error(message);
  }
  return r.json();
}
export function watch(
  id: string,
  receive: (job: Job) => void,
  fail: (e: string) => void,
) {
  let stopped = false;
  let timer: number | undefined;
  const ws = new WebSocket(
    (location.protocol === "https:" ? "wss:" : "ws:") +
      "//" +
      location.host +
      "/ws/jobs/" +
      id,
  );
  const poll = async () => {
    if (stopped) return;
    try {
      const j = await api<Job>("/jobs/" + id);
      receive(j);
      if (!terminal(j.status)) timer = window.setTimeout(poll, 800);
    } catch (e) {
      fail(String(e));
    }
  };
  ws.onmessage = (e) => {
    let j = JSON.parse(e.data);
    if (j.error && !j.status) fail(j.error);
    else receive(j);
  };
  ws.onclose = () => {
    if (!stopped) poll();
  };
  return () => {
    stopped = true;
    ws.close();
    clearTimeout(timer);
  };
}
