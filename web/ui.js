// Shared by every view

export const $ = (id) => document.getElementById(id);
export const still = matchMedia("(prefers-reduced-motion: reduce)");
export const FONT = '"Host Grotesk", "Helvetica Neue", Arial, sans-serif';
export const GROUPS = [["CPU", 0, 4], ["Memory", 4, 8], ["Disk", 8, 16], ["Swap", 16, 18], ["Network", 18, 22], ["TCP", 22, 34], ["UDP", 34, 38]];
export const GROUND = "#11110f", PALE = "#eceae2", EARLY = "#ffb02e", DIM = "#98958a";
export const percent = (v) => `${Math.round(v * 100)}%`;
export const minutes = (n) => `${n} minute${n === 1 ? "" : "s"}`;

// Calm to critical, where 1 is the paging line
const STOPS = [[0, [74, 73, 68]], [0.6, [130, 127, 116]], [1, [255, 196, 92]], [2, [255, 140, 46]], [5, [255, 74, 31]]];
export function severity(v) {
  const i = Math.max(1, STOPS.findIndex(([at]) => at >= v)), [a, from] = STOPS[v >= 5 ? 3 : i - 1], [b, to] = STOPS[v >= 5 ? 4 : i];
  const p = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return `rgb(${from.map((x, k) => Math.round(x + (to[k] - x) * p)).join()})`;
}

export const PLAIN = {
  cpu_r: "CPU use", load_1: "Load, 1 min", load_5: "Load, 5 min", load_15: "Load, 15 min", mem_shmem: "Shared memory", mem_u: "Memory used", mem_u_e: "Memory used by programs", total_mem: "Total memory",
  disk_q: "Disk queue", disk_r: "Disk reads", disk_rb: "Disk bytes read", disk_svc: "Disk service time", disk_u: "Disk busy", disk_w: "Disk writes", disk_wa: "Disk wait", disk_wb: "Disk bytes written", si: "Swap in", so: "Swap out",
  eth1_fi: "Network bytes in", eth1_fo: "Network bytes out", eth1_pi: "Network packets in", eth1_po: "Network packets out", tcp_tw: "Closing connections", tcp_use: "Open sockets", active_opens: "New outgoing connections",
  curr_estab: "Live connections", in_errs: "Network errors", in_segs: "TCP packets in", listen_overflows: "Refused connections", out_rsts: "Connection resets", out_segs: "TCP packets out", passive_opens: "New incoming connections",
  retransegs: "Resent packets", tcp_timeouts: "Connection timeouts", udp_in_dg: "UDP in", udp_out_dg: "UDP out", udp_rcv_buf_errs: "UDP receive errors", udp_snd_buf_errs: "UDP send errors",
};

export const CHECKS = { // first thing to look at, by the part of the server that moved first
  CPU: "Find the busiest process, and roll back the last deploy if load keeps climbing.",
  Memory: "Look for a process whose memory only grows, and restart it before the server starts swapping.",
  Disk: "See which process is filling the disk queue, and throttle or move it.",
  Swap: "The server is already swapping. Free memory first.",
  Network: "Compare traffic with a neighbouring server to rule out a surge.",
  TCP: "Look for connections that never close, or a slow dependency being retried.",
  UDP: "Check what is sending datagrams, starting with DNS and metrics agents.",
};

export const groupOf = (j) => GROUPS.find(([, a, b]) => j >= a && j < b)?.[0] ?? "";

export function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}

export async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// Sharp canvas sized to its box. Returns null while hidden.
export function paper(canvas) {
  const W = canvas.clientWidth, H = canvas.clientHeight, dpr = devicePixelRatio || 1;
  if (!W) return null;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.textBaseline = "middle";
  c.lineJoin = "round";
  return { c, W, H };
}
