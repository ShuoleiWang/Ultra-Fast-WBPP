import { useEffect, useRef, useState } from "react";
import { desktopBridge } from "../bridge";
import type { CometAnchor, CometOptions, CometPlan } from "../types";

/**
 * Comet mode: one toggle. The engine finds and tracks the comet itself; the
 * anchor picker is an optional manual override whose marks are sent only once
 * every session has both of them.
 */
export function useComet(paths: string[], compatible: boolean) {
  const [enabled, setEnabledState] = useState(false);
  const [manualOpen, setManualOpen] = useState(false);
  const [plan, setPlan] = useState<CometPlan>();
  const [marks, setMarks] = useState<Record<string, CometAnchor>>({});
  const [gap, setGapValue] = useState(90);
  const [slices, setSlices] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>();
  const generation = useRef(0);
  const key = JSON.stringify(paths);
  const reset = () => {
    generation.current++;
    setMarks({});
    setPlan(undefined);
    setLoading(false);
    setError(undefined);
  };
  useEffect(() => {
    reset();
  }, [key]);
  const setEnabled = (desired: boolean) => {
    reset();
    setManualOpen(false);
    setEnabledState(desired);
  };
  const setGap = (minutes: number) => {
    reset();
    setGapValue(minutes);
  };
  const measure = async (indices?: number[][]) => {
    const token = ++generation.current;
    setLoading(true);
    setError(undefined);
    try {
      const result = await desktopBridge.cometPlan(paths, gap, indices);
      if (token !== generation.current) return;
      setPlan(result);
      if (!indices) setMarks({});
    } catch (err) {
      if (token === generation.current) setError(String(err));
    } finally {
      if (token === generation.current) setLoading(false);
    }
  };
  /** Opens the manual picker and loads its frames, so marking is the only step left. */
  const openManual = () => {
    setEnabledState(true);
    setManualOpen(true);
    if (!plan && !loading && paths.length >= 3) void measure();
  };
  const select = (index: number, which: number, frame: number) => {
    if (!plan) return;
    const pairs = plan.sessions.map((s) => [...s.indices]);
    pairs[index][which] = frame;
    void measure(pairs);
  };
  const mark = (anchor: CometAnchor) => setMarks((old) => ({ ...old, [anchor.sourceSha256]: anchor }));
  const anchors = plan?.sessions.flatMap((s) => s.indices.map((i) => marks[s.frames[i].sourceSha256 ?? ""])) ?? [];
  const anchorsComplete = !loading && !error && !!plan?.sessions.length && anchors.every(Boolean);
  const options: CometOptions | undefined =
    enabled && compatible
      ? anchorsComplete
        ? { enabled: true, slices, anchors, gapMinutes: gap }
        : { enabled: true, slices }
      : undefined;
  return {
    enabled,
    setEnabled,
    manualOpen,
    setManualOpen,
    openManual,
    loading,
    error,
    gap,
    setGap,
    slices,
    setSlices,
    plan,
    marks,
    mark,
    measure,
    select,
    compatible,
    available: paths.length >= 3,
    anchorsComplete,
    options,
    blocked: enabled && !compatible,
  };
}
