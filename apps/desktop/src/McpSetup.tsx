import { useRef, useState } from "react";
import { localMcpConfig } from "./bridge";
import type { Translator } from "./i18n";

/** Show the exact command and folder grants before the user copies them. */
export function McpSetup({ t }: { t: Translator }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const text = useRef<HTMLTextAreaElement>(null);
  const [config, setConfig] = useState("");
  const [status, setStatus] = useState("");

  async function choose() {
    setStatus("");
    try {
      const next = await localMcpConfig();
      if (next) setConfig(next);
    } catch (error) {
      setStatus(String(error));
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(config);
      setStatus(t("mcpCopied"));
    } catch {
      text.current?.select();
      setStatus(t("mcpManualCopy"));
    }
  }

  return (
    <>
      <button type="button" className="btn quiet" title={t("mcpTitle")} onClick={() => dialog.current?.showModal()}>
        MCP
      </button>
      <dialog ref={dialog} className="mcp-setup" aria-labelledby="mcp-title" data-tauri-drag-region="false">
        <h2 id="mcp-title">{t("mcpTitle")}</h2>
        <p>{t("mcpAccess")}</p>
        <button className="btn" type="button" onClick={() => void choose()}>
          {t("mcpFolders")}
        </button>
        {config && (
          <textarea ref={text} readOnly aria-label={t("mcpTitle")} className="selectable" rows={11} value={config} />
        )}
        <p role="status">{status}</p>
        <form method="dialog">
          <button className="btn">{t("mcpClose")}</button>
          <button type="button" className="btn primary" disabled={!config} onClick={() => void copy()}>
            {t("mcpCopy")}
          </button>
        </form>
      </dialog>
    </>
  );
}
