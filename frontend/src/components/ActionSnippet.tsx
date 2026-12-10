import { useEffect, useRef, useState } from "react";
import { copyTextToClipboard } from "../lib/export";
import { renderWorkflowYaml } from "../lib/workflowTemplate";

interface ActionSnippetProps {
  owner: string;
  name: string;
}

export function ActionSnippet({ owner, name }: ActionSnippetProps) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const workflowYaml = renderWorkflowYaml(owner, name);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = async (): Promise<void> => {
    const ok = await copyTextToClipboard(workflowYaml);
    if (!ok) {
      return;
    }
    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopied(false);
      timerRef.current = null;
    }, 2000);
  };

  return (
    <details className="action-snippet">
      <summary className="action-summary">Add to pull requests</summary>
      <div className="action-snippet-body">
        <div className="action-snippet-bar">
          <p className="action-snippet-note">
            Add this workflow to {owner}/{name} to comment on pull requests.
          </p>
          <button
            type="button"
            className="text-action-btn"
            onClick={() => void handleCopy()}
          >
            {copied ? "Copied" : "Copy workflow"}
          </button>
          <span className="visually-hidden" aria-live="polite">
            {copied ? "Copied" : ""}
          </span>
        </div>
        <pre className="workflow-pre">
          <code>{workflowYaml}</code>
        </pre>
      </div>
    </details>
  );
}
