import Plotly from "plotly.js-dist-min";
import { useEffect, useRef } from "react";
export default function Plot({
  data,
  layout = {},
  height = 250,
}: {
  data: any[];
  layout?: any;
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const axis = {
      gridcolor: "#2c3038",
      zerolinecolor: "#253553",
      tickfont: { color: "#bdc2cc", size: 12 },
      titlefont: { color: "#bdc2cc", size: 11 },
    };
    Plotly.react(
      ref.current,
      data,
      {
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { family: "Inter, system-ui", color: "#c9d9ed", size: 11 },
        margin: { l: 48, r: 18, b: 42, t: 12 },
        colorway: ["#56e2ec", "#a78bfa", "#4e8de9", "#f4b36a"],
        legend: { orientation: "h", y: 1.15 },
        ...layout,
        xaxis: { ...axis, ...layout.xaxis },
        yaxis: { ...axis, ...layout.yaxis },
      },
      { displayModeBar: false, responsive: true },
    );
    const el = ref.current;
    const obs = new ResizeObserver(() => Plotly.Plots.resize(el));
    obs.observe(el);
    return () => obs.disconnect();
  }, [data, layout]);
  useEffect(
    () => () => {
      if (ref.current) Plotly.purge(ref.current);
    },
    [],
  );
  return <div ref={ref} className="plot" style={{ height }} />;
}
