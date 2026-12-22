import React, { useEffect, useState } from 'react';
import type { AgentExecutionState, LiveDebateState, LiveStepStatus } from '../types/api';
import { MarkdownRenderer } from './MarkdownRenderer';

interface LoadingIndicatorProps {
  liveState?: LiveDebateState | null;
}

const DEFAULT_STEPS: LiveDebateState['steps'] = {
  planner: { state: 'waiting' },
  executor_a: { state: 'waiting' },
  executor_b: { state: 'waiting' },
  retrieval: { state: 'waiting' },
  claim_verifier: { state: 'waiting' },
  critic: { state: 'waiting' },
  judge: { state: 'waiting' },
};

const STAGE_META: Array<{
  key: keyof LiveDebateState['steps'];
  name: string;
  desc: string;
}> = [
  { key: 'planner', name: 'Planner Agent', desc: 'Decomposing problem into constraints & subtasks' },
  { key: 'executor_a', name: 'Executor A', desc: 'Deductive & first-principles candidate generation' },
  { key: 'executor_b', name: 'Executor B', desc: 'Empirical & comparative candidate generation' },
  { key: 'retrieval', name: 'Evidence Retrieval', desc: 'Fetching external evidence & normalising source URLs' },
  { key: 'claim_verifier', name: 'Claim Verification', desc: 'Auditing factual assertions against retrieved evidence' },
  { key: 'critic', name: 'Critic Agent', desc: 'Challenging contradictions, omissions & logical flaws' },
  { key: 'judge', name: 'Judge Agent', desc: 'Adjudicating final synthesis and preserved uncertainties' },
];

function stateLabel(state: AgentExecutionState): string {
  switch (state) {
    case 'running':
      return 'Running';
    case 'completed':
      return 'Completed';
    case 'failed':
      return 'Failed';
    case 'skipped':
      return 'Skipped';
    case 'waiting':
    default:
      return 'Waiting';
  }
}

function stateBadgeClass(state: AgentExecutionState): string {
  switch (state) {
    case 'running':
      return 'badge-accent';
    case 'completed':
      return 'badge-success';
    case 'failed':
      return 'badge-error';
    case 'skipped':
      return 'badge-neutral';
    case 'waiting':
    default:
      return 'badge-outline';
  }
}

export const LoadingIndicator: React.FC<LoadingIndicatorProps> = ({ liveState }) => {
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!liveState?.startedAtMs) return;
    const update = () => setElapsedSec(Math.max(0, (Date.now() - liveState.startedAtMs) / 1000));
    update();
    const timer = setInterval(update, 500);
    return () => clearInterval(timer);
  }, [liveState?.startedAtMs]);

  const steps = liveState?.steps ?? DEFAULT_STEPS;
  const completedCount = Object.values(steps).filter((s) => s.state === 'completed').length;
  const runningNames = STAGE_META.filter((m) => steps[m.key].state === 'running').map((m) => m.name);

  return (
    <div className="loading-card" role="status" aria-live="polite" data-testid="live-execution-panel">
      <div className="loading-header">
        <div className="pulsing-spinner" aria-hidden="true">
          <div className="inner-ring" />
          <div className="outer-ring" />
        </div>
        <div className="loading-header-text">
          <h3 className="loading-title">Orchestrating Adversarial Collaborative Debate</h3>
          <p className="loading-subtitle">
            {liveState?.currentStage || 'Connecting to VADER live execution stream...'}
          </p>
          <div className="badge-row" style={{ marginTop: '8px', display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            <span className="round-badge">
              Round {liveState?.currentRound ?? 0} / {liveState?.maxRounds ?? 2}
            </span>
            <span className="round-badge">
              Completed: {completedCount}/{STAGE_META.length}
            </span>
            {runningNames.length > 0 && (
              <span className="status-badge badge-accent">
                Active: {runningNames.join(', ')}
              </span>
            )}
            {liveState?.startedAtMs && (
              <span className="round-badge" data-testid="live-elapsed-time">
                Elapsed: {elapsedSec.toFixed(1)}s
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="pipeline-steps">
        {STAGE_META.map((stage, idx) => {
          const stepStatus: LiveStepStatus = steps[stage.key];
          const isCurrent = stepStatus.state === 'running';
          const isPassed = stepStatus.state === 'completed';

          return (
            <div
              key={stage.key}
              className={`pipeline-step ${isCurrent ? 'active' : ''} ${isPassed ? 'completed' : ''}`}
              data-testid={`live-step-${stage.key}`}
            >
              <div className="step-icon-col">
                <div className="step-bullet">
                  {isPassed ? (
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                      <polyline points="20 6 9 17 4 12"></polyline>
                    </svg>
                  ) : (
                    <span>{idx + 1}</span>
                  )}
                </div>
                {idx < STAGE_META.length - 1 && <div className="step-line" />}
              </div>
              <div className="step-body" style={{ width: '100%' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <div className="step-name">{stage.name}</div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    {stepStatus.durationMs != null && (
                      <span className="round-badge">{(stepStatus.durationMs / 1000).toFixed(2)}s</span>
                    )}
                    <span className={`status-badge ${stateBadgeClass(stepStatus.state)}`} data-testid={`live-state-${stage.key}`}>
                      {stateLabel(stepStatus.state)}
                    </span>
                  </div>
                </div>
                <div className="step-desc">{stepStatus.summary || stage.desc}</div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Live Planner Subtasks */}
      {liveState && liveState.subtasks.length > 0 && (
        <div className="subtasks-section" style={{ marginTop: '16px' }} data-testid="live-subtasks">
          <h4 className="subtasks-title">Planner Decomposition</h4>
          <ul className="subtasks-list">
            {liveState.subtasks.map((sub, i) => (
              <li key={i} className="subtask-item">
                <span className="subtask-num">{i + 1}</span>
                <span className="subtask-text">{sub}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Side-by-side Live Executor Outputs */}
      {liveState && (steps.executor_a.output || steps.executor_b.output) && (
        <div className="executors-grid" style={{ marginTop: '16px' }} data-testid="live-executors-grid">
          {steps.executor_a.output && (
            <div className="executor-card card-executor-a" data-testid="live-output-executor_a">
              <div className="executor-card-header">
                <div className="executor-title-row">
                  <span className="executor-role-badge badge-role-a">Executor A</span>
                  <span className="strategy-tag">Live Output</span>
                </div>
              </div>
              <div className="executor-card-body">
                <MarkdownRenderer content={steps.executor_a.output} />
              </div>
            </div>
          )}
          {steps.executor_b.output && (
            <div className="executor-card card-executor-b" data-testid="live-output-executor_b">
              <div className="executor-card-header">
                <div className="executor-title-row">
                  <span className="executor-role-badge badge-role-b">Executor B</span>
                  <span className="strategy-tag">Live Output</span>
                </div>
              </div>
              <div className="executor-card-body">
                <MarkdownRenderer content={steps.executor_b.output} />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Live Retrieval & Verification Snapshot */}
      {liveState && (liveState.sources.length > 0 || liveState.verificationReport) && (
        <div
          style={{
            marginTop: '16px',
            padding: '12px 14px',
            borderRadius: '8px',
            background: 'rgba(148, 163, 184, 0.08)',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            fontSize: '0.86rem',
          }}
          data-testid="live-verification-summary"
        >
          <div>
            <strong>Retrieved Sources:</strong> {liveState.sources.length}
          </div>
          {liveState.verificationReport && (
            <div style={{ marginTop: '4px' }}>
              <strong>Claim Verification ({liveState.verificationReport.report_status}):</strong>{' '}
              {liveState.verificationReport.summary}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
