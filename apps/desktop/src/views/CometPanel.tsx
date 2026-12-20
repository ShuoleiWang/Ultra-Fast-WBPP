import { useEffect, useRef } from "react";
import type { Translator } from "../i18n";
import type { Workflow } from "./common";
import type { CometAnchor, CometFrame } from "../types";

function AnchorPreview({
  frame,
  anchor,
  mark,
  disabled,
  t,
}: {
  frame: CometFrame;
  anchor?: CometAnchor;
  mark: (point: CometAnchor) => void;
  disabled: boolean;
  t: Translator;
}) {
  const point = (fx: number, fy: number) => {
    if (!frame.sourceSha256) return;
    mark({
      sourceSha256: frame.sourceSha256,
      x: Math.min(frame.width - 1, Math.max(0, fx * frame.width - 0.5)),
      y: Math.min(frame.height - 1, Math.max(0, fy * frame.height - 0.5)),
    });
  };
  const x = ((anchor?.x ?? (frame.width - 1) / 2) + 0.5) / frame.width;
  const y = ((anchor?.y ?? (frame.height - 1) / 2) + 0.5) / frame.height;
  return (
    <button
      className="comet-mark"
      type="button"
      disabled={disabled}
      aria-label={t("cometMark", { name: frame.name })}
      onClick={(e) => {
        if (e.detail === 0) {
          point(x, y);
          return;
        }
        const box = e.currentTarget.getBoundingClientRect();
        if (box.width && box.height) point((e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height);
      }}
      onKeyDown={(e) => {
        const n = e.shiftKey ? 12 : 1;
        const dx = e.key === "ArrowLeft" ? -n : e.key === "ArrowRight" ? n : 0;
        const dy = e.key === "ArrowUp" ? -n : e.key === "ArrowDown" ? n : 0;
        if (dx || dy) {
          e.preventDefault();
          point(x + dx / frame.width, y + dy / frame.height);
        }
      }}
    >
      <img draggable={false} alt="" src={frame.preview} />
      {anchor && <span className="comet-reticle" style={{ left: x * 100 + "%", top: y * 100 + "%" }} />}
    </button>
  );
}

export function CometPanel({ workflow, t }: { workflow: Workflow; t: Translator }) {
  const v = workflow.comet;
  const locked = workflow.runNavigationLocked;
  const manual = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    if (v.manualOpen) manual.current?.scrollIntoView?.({ block: "nearest" });
  }, [v.manualOpen]);
  return (
    <div className="panel-body comet-panel">
      <label>
        <input type="checkbox" checked={v.enabled} disabled={locked} onChange={(e) => v.setEnabled(e.target.checked)} />{" "}
        {t("cometMode")}
      </label>
      {v.enabled &&
        (!v.compatible ? (
          <p role="alert">{t("cometIncompatible")}</p>
        ) : (
          <>
            <p className="hint">{t("cometHelp")}</p>
            <label>
              {t("cometSlices")}{" "}
              <select disabled={locked} value={v.slices} onChange={(e) => v.setSlices(Number(e.target.value))}>
                {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                  <option value={n} key={n}>
                    {n === 1 ? t("cometFull") : n}
                  </option>
                ))}
              </select>
            </label>
            <details
              ref={manual}
              className="disclosure comet-manual"
              open={v.manualOpen}
              onToggle={(e) => v.setManualOpen(e.currentTarget.open)}
            >
              <summary>
                <span>{t("cometManual")}</span>
                <small>{v.anchorsComplete ? t("cometManualUsed") : t("cometManualOptional")}</small>
              </summary>
              <div className="details-content">
                <p className="hint">{t("cometManualHelp")}</p>
                <div className="row-actions">
                  <label>
                    {t("cometGap")}{" "}
                    <select
                      disabled={locked || v.loading}
                      value={v.gap}
                      onChange={(e) => v.setGap(Number(e.target.value))}
                    >
                      {[15, 30, 60, 90, 120, 180, 360].map((n) => (
                        <option key={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => void v.measure()}
                    disabled={locked || v.loading || !v.available}
                  >
                    {v.loading ? t("cometPreparing") : t("cometPlan")}
                  </button>
                </div>
                {v.error && <p role="alert">{v.error}</p>}
                {v.plan?.sessions.map((s, j) => (
                  <fieldset key={j} disabled={v.loading || locked}>
                    <legend>{t("cometSession", { number: j + 1, count: s.frames.length })}</legend>
                    <div className="comet-pair">
                      {s.indices.map((i, which) => {
                        const frame = s.frames[i],
                          anchor = v.marks[frame.sourceSha256 ?? ""];
                        return (
                          <div key={which}>
                            <label>
                              {which ? t("cometEnd") : t("cometStart")}
                              <select value={i} onChange={(e) => v.select(j, which, Number(e.target.value))}>
                                {s.frames.map((a, k) => (
                                  <option key={k} value={k} disabled={which ? k <= s.indices[0] : k >= s.indices[1]}>
                                    {a.midpointUtc.slice(0, 19).replace("T", " ")} UTC · {a.filter}
                                  </option>
                                ))}
                              </select>
                            </label>
                            <AnchorPreview
                              frame={frame}
                              anchor={anchor}
                              mark={v.mark}
                              disabled={locked || v.loading}
                              t={t}
                            />
                            <small className="tnum">
                              {anchor ? "X " + anchor.x.toFixed(1) + " · Y " + anchor.y.toFixed(1) : t("cometMissing")}
                            </small>
                          </div>
                        );
                      })}
                    </div>
                  </fieldset>
                ))}
              </div>
            </details>
            <p className="hint">{t("cometLimits")}</p>
          </>
        ))}
    </div>
  );
}
