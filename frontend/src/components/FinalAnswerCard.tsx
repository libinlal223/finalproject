import React, { useState } from 'react';
import type { ClaimVerificationReport, DebateStatus, QueryTelemetry } from '../types/api';

interface FinalAnswerCardProps {
  finalAnswer: string | null;
  status: DebateStatus;
  roundsCompleted: number;
  subtasks: string[];
  verdictSummary?: string | null;
  unresolvedUncertainties?: string[];
  totalDurationMs?: number | null;
  verificationReport?: ClaimVerificationReport | null;
  telemetry?: QueryTelemetry | null;
  onReset: () => void;
}

export const FinalAnswerCard: React.FC<FinalAnswerCardProps> = ({
  finalAnswer,
  status,
  roundsCompleted,
  subtasks,
  verdictSummary,
  unresolvedUncertainties,
  totalDurationMs,
  verificationReport,
  telemetry,
  onReset,
}) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!finalAnswer) return;
    try {
      await navigator.clipboard.writeText(finalAnswer);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
    }
  };

  const isUnadjudicatedFallback =
    status === 'error' ||
    (finalAnswer?.startsWith('[UNADJUDICATED FALLBACK') ?? false) ||
    (verdictSummary?.toLowerCase().includes('unadjudicated') ?? false);

  const getStatusBadge = (s: DebateStatus) => {
    if (isUnadjudicatedFallback) {
      return <span className="status-badge badge-error">Unadjudicated Fallback (Judge Failed)</span>;
    }
    switch (s) {
      case 'completed':
        return <span className="status-badge badge-success">Adjudicated by Judge</span>;
      case 'converged':
        return <span className="status-badge badge-converged">Debate Converged</span>;
      case 'max_rounds':
        return <span className="status-badge badge-warning">Max Rounds Reached</span>;
      case 'error':
        return <span className="status-badge badge-error">Halted on Error</span>;
      default:
        return <span className="status-badge badge-neutral">{s}</span>;
    }
  };

  const getVerificationBadge = () => {
    if (!verificationReport) return null;
    switch (verificationReport.report_status) {
      case 'unavailable':
        return (
          <span className="status-badge badge-warning" data-testid="verification-status-badge">
            External Evidence: Unavailable
          </span>
        );
      case 'failed':
        return (
          <span className="status-badge badge-error" data-testid="verification-status-badge">
            External Evidence: Failed
          </span>
        );
      case 'partial':
        return (
          <span className="status-badge badge-warning" data-testid="verification-status-badge">
            External Evidence: Partial ({verificationReport.claims_checked}/{verificationReport.results.length} checked)
          </span>
        );
      case 'completed':
        return verificationReport.evidence_count > 0 ? (
          <span className="status-badge badge-success" data-testid="verification-status-badge">
            External Evidence: Checked ({verificationReport.evidence_count} sources)
          </span>
        ) : (
          <span className="status-badge badge-warning" data-testid="verification-status-badge">
            External Evidence: 0 Sources Found
          </span>
        );
      case 'no_claims':
      default:
        return (
          <span className="status-badge badge-neutral" data-testid="verification-status-badge">
            External Evidence: No Claims Checked
          </span>
        );
    }
  };

  const isVerificationUnavailable =
    status !== 'error' &&
    verificationReport &&
    (verificationReport.report_status === 'unavailable' ||
      verificationReport.report_status === 'failed' ||
      (verificationReport.report_status === 'partial' && verificationReport.evidence_count === 0) ||
      (verificationReport.report_status === 'completed' && verificationReport.evidence_count === 0));

  return (
    <div className="final-answer-card">
      <div className="card-top-bar">
        <div className="card-heading-group">
          <div className="judge-badge-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
              <polyline points="14 2 14 8 20 8"></polyline>
              <line x1="16" y1="13" x2="8" y2="13"></line>
              <line x1="16" y1="17" x2="8" y2="17"></line>
              <polyline points="10 9 9 9 8 9"></polyline>
            </svg>
          </div>
          <div>
            <h2 className="card-main-title">
              {isUnadjudicatedFallback ? 'Candidate Output (Unadjudicated Fallback)' : 'Final Synthesis & Adjudication'}
            </h2>
            <div className="badge-row">
              {getStatusBadge(status)}
              {getVerificationBadge()}
              <span className="round-badge">
                {roundsCompleted} {roundsCompleted === 1 ? 'Round' : 'Rounds'} Completed
              </span>
              {totalDurationMs !== undefined && totalDurationMs !== null && (
                <span className="round-badge duration-badge" title="Total Pipeline Duration">
                  ⏱️ {(totalDurationMs / 1000).toFixed(1)}s
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="card-actions-row">
          <button
            type="button"
            className="action-btn"
            onClick={handleCopy}
            disabled={!finalAnswer}
            title="Copy answer to clipboard"
          >
            {copied ? (
              <>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
                <span>Copied</span>
              </>
            ) : (
              <>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                </svg>
                <span>Copy</span>
              </>
            )}
          </button>
          <button
            type="button"
            className="action-btn action-btn-primary"
            onClick={onReset}
            title="Submit another analytical query"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="12" y1="5" x2="12" y2="19"></line>
              <line x1="5" y1="12" x2="19" y2="12"></line>
            </svg>
            <span>New Debate</span>
          </button>
        </div>
      </div>

      <div className="final-answer-body">
        {finalAnswer ? (
          <div className="answer-text-content">
            {finalAnswer.startsWith('[UNADJUDICATED FALLBACK CANDIDATE') && (
              <div
                className="unadjudicated-fallback-warning"
                data-testid="unadjudicated-warning"
                style={{
                  padding: '12px 16px',
                  marginBottom: '16px',
                  borderRadius: '8px',
                  background: 'rgba(239, 68, 68, 0.12)',
                  border: '1px solid rgba(239, 68, 68, 0.35)',
                  color: '#FCA5A5',
                  fontSize: '0.875rem',
                  lineHeight: '1.4',
                }}
              >
                <strong>Unadjudicated Fallback Notice:</strong> Debate stopped before adjudication.
                The following candidate output has NOT been evaluated, verified, or synthesized by the Judge.
              </div>
            )}
            {isVerificationUnavailable && (
              <div
                className="verification-unavailable-notice"
                data-testid="verification-unavailable-notice"
                style={{
                  padding: '12px 16px',
                  marginBottom: '16px',
                  borderRadius: '8px',
                  background: 'rgba(245, 158, 11, 0.12)',
                  border: '1px solid rgba(245, 158, 11, 0.35)',
                  color: '#FCD34D',
                  fontSize: '0.875rem',
                  lineHeight: '1.4',
                }}
              >
                <strong>External Evidence Verification Unavailable:</strong> Judge adjudication completed,
                but external evidence verification was unavailable ({verificationReport?.evidence_count ?? 0} sources retrieved).
                The Judge did not independently verify unsupported claims against external sources.
              </div>
            )}
            {finalAnswer.split('\n\n').map((paragraph, idx) => (
              <p key={idx} className="answer-paragraph">
                {paragraph}
              </p>
            ))}
          </div>
        ) : (
          <div className="no-answer-notice">
            No final synthesis was produced. Please review the trace logs for details.
          </div>
        )}
      </div>

      {telemetry && (
        <div
          className="telemetry-summary-bar"
          data-testid="query-telemetry"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '12px',
            padding: '10px 14px',
            marginBottom: '14px',
            borderRadius: '8px',
            background: 'rgba(148, 163, 184, 0.08)',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            fontSize: '0.82rem',
            color: '#CBD5E1',
          }}
        >
          <span>
            <strong>API Calls:</strong> {telemetry.api_calls_made}
          </span>
          <span>
            <strong>Duration:</strong>{' '}
            {(telemetry.total_duration_ms ?? totalDurationMs) != null
              ? `${((telemetry.total_duration_ms ?? totalDurationMs ?? 0) / 1000).toFixed(1)}s`
              : 'Unavailable'}
          </span>
          <span>
            <strong>Tokens:</strong>{' '}
            {telemetry.usage_status === 'unavailable' || telemetry.total_tokens == null
              ? 'Unavailable'
              : `${telemetry.total_tokens} (in: ${telemetry.prompt_tokens ?? 0}, out: ${telemetry.completion_tokens ?? 0})${telemetry.usage_status === 'partial' ? ' [partial]' : ''
              }`}
          </span>
          {telemetry.providers_used.length > 0 && (
            <span>
              <strong>Providers:</strong> {telemetry.providers_used.join(', ')}
            </span>
          )}
          {telemetry.models_used.length > 0 && (
            <span>
              <strong>Models:</strong> {telemetry.models_used.join(', ')}
            </span>
          )}
        </div>
      )}

      {verdictSummary && (
        <div className="verdict-summary-callout" data-testid="verdict-summary">
          <div className="verdict-summary-header">
            <span className="verdict-summary-label">
              {status === 'completed' || status === 'converged'
                ? 'Judge Adjudication Rationale'
                : 'Adjudication Fallback & Status Rationale'}
            </span>
          </div>
          <p className="verdict-summary-text">{verdictSummary}</p>
        </div>
      )}

      {unresolvedUncertainties && unresolvedUncertainties.length > 0 && (
        <div className="unresolved-uncertainties-section" data-testid="unresolved-uncertainties">
          <h4 className="uncertainties-title">Epistemic Uncertainty & Unresolved Boundaries</h4>
          <ul className="uncertainties-list">
            {unresolvedUncertainties.map((item, idx) => (
              <li key={idx} className="uncertainty-item">
                <span className="uncertainty-bullet" />
                <span className="uncertainty-text">{item}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {subtasks && subtasks.length > 0 && (
        <div className="subtasks-section">
          <h4 className="subtasks-title">Planner Analytical Decomposition</h4>
          <ul className="subtasks-list">
            {subtasks.map((subtask, index) => (
              <li key={index} className="subtask-item">
                <span className="subtask-num">{index + 1}</span>
                <span className="subtask-text">{subtask}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
