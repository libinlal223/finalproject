import type { DebateStreamEvent, HealthResponse, QueryRequest, QueryResponse, ErrorDetail } from '../types/api';

const DEFAULT_API_BASE = 'http://localhost:8000';

export function getApiBaseUrl(): string {
  const url = import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE;
  return url.replace(/\/+$/, '');
}

export class ApiError extends Error {
  public readonly code: string;
  public readonly status: number;
  public readonly details?: Record<string, unknown> | null;

  constructor(message: string, status: number, code: string = 'api_error', details?: Record<string, unknown> | null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

/**
 * Submit a query to the VADER multi-agent debate orchestrator.
 */
export async function submitQuery(
  request: QueryRequest,
  signal?: AbortSignal,
): Promise<QueryResponse> {
  const baseUrl = getApiBaseUrl();
  const endpoint = `${baseUrl}/api/query`;

  let response: Response;
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(request),
      signal,
    });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('Request was aborted.', 0, 'aborted');
    }
    const msg = err instanceof Error ? err.message : 'Network request failed';
    throw new ApiError(
      `Unable to connect to VADER backend at ${baseUrl}. Ensure backend is running. (${msg})`,
      0,
      'network_error',
    );
  }

  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new ApiError(
      `Invalid response format from server (status ${response.status}). Expected JSON.`,
      response.status,
      'invalid_json',
    );
  }

  if (!response.ok) {
    const errorPayload = data as Partial<ErrorDetail>;
    const errorMessage = errorPayload.message || `Request failed with status ${response.status}`;
    const errorCode = errorPayload.error || `http_${response.status}`;
    throw new ApiError(errorMessage, response.status, errorCode, errorPayload.details);
  }

  return data as QueryResponse;
}

/**
 * Stream a multi-agent debate query via Server-Sent Events (POST /api/query/stream).
 */
export async function streamQuery(
  request: QueryRequest,
  onEvent: (event: DebateStreamEvent) => void,
  signal?: AbortSignal,
): Promise<QueryResponse> {
  const baseUrl = getApiBaseUrl();
  const endpoint = `${baseUrl}/api/query/stream`;

  let response: Response;
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(request),
      signal,
    });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('Request was aborted.', 0, 'aborted');
    }
    const msg = err instanceof Error ? err.message : 'Network request failed';
    throw new ApiError(
      `Unable to connect to VADER backend at ${baseUrl}. Ensure backend is running. (${msg})`,
      0,
      'network_error',
    );
  }

  if (!response.ok) {
    let errorMessage = `Request failed with status ${response.status}`;
    let errorCode = `http_${response.status}`;
    let details: Record<string, unknown> | null | undefined;
    try {
      const payload = (await response.json()) as Partial<ErrorDetail>;
      errorMessage = payload.message || errorMessage;
      errorCode = payload.error || errorCode;
      details = payload.details;
    } catch {
      /* ignore non-json error */
    }
    throw new ApiError(errorMessage, response.status, errorCode, details);
  }

  if (!response.body) {
    throw new ApiError('Streaming response body is unavailable.', response.status, 'stream_unavailable');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalResponse: QueryResponse | null = null;
  let streamError: string | null = null;

  const processFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    const dataLines: string[] = [];
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue; // skip comments / heartbeats
      if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;

    const parsed = JSON.parse(dataLines.join('\n')) as DebateStreamEvent;
    onEvent(parsed);

    if (parsed.event === 'query_completed' && parsed.data?.response) {
      finalResponse = parsed.data.response as QueryResponse;
    } else if (parsed.event === 'query_error') {
      if (parsed.data?.response) {
        finalResponse = parsed.data.response as QueryResponse;
      } else {
        streamError = (parsed.data?.error_message as string) || parsed.summary || 'Debate stream error.';
      }
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || '';
      for (const frame of frames) {
        if (frame.trim()) {
          processFrame(frame);
        }
      }
    }
    if (buffer.trim()) {
      processFrame(buffer);
    }
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('Request was aborted.', 0, 'aborted');
    }
    if (err instanceof ApiError) throw err;
    const msg = err instanceof Error ? err.message : 'Stream interrupted';
    throw new ApiError(`Live stream interrupted: ${msg}`, 0, 'stream_error');
  }

  if (streamError) {
    throw new ApiError(streamError, 500, 'stream_error');
  }
  if (!finalResponse) {
    throw new ApiError('Stream ended before final debate response arrived.', 500, 'incomplete_stream');
  }
  return finalResponse;
}

/**
 * Query the backend health check endpoint.
 */
export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const baseUrl = getApiBaseUrl();
  const endpoint = `${baseUrl}/api/health`;

  try {
    const res = await fetch(endpoint, {
      headers: { Accept: 'application/json' },
      signal,
    });
    if (!res.ok) {
      throw new ApiError(`Health check returned status ${res.status}`, res.status);
    }
    return (await res.json()) as HealthResponse;
  } catch (err: unknown) {
    if (err instanceof ApiError) throw err;
    const msg = err instanceof Error ? err.message : 'Connection failed';
    throw new ApiError(`Backend unreachable at ${baseUrl}: ${msg}`, 0, 'network_error');
  }
}
