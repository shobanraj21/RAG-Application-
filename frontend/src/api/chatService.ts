import { ChatResponse, HistoryItem } from '../types';

const API_BASE = '/api';

export interface SessionResponse {
  session_id: string;
  name: string;
  created_at: string;
}

export interface CreateSessionResponse {
  session_id: string;
  name: string;
}

export const createSession = async (): Promise<CreateSessionResponse> => {
  const response = await fetch(`${API_BASE}/session`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' }
  });

  if (!response.ok) {
    throw new Error('Failed to create session');
  }

  return response.json();
};

export const loadSessions = async (): Promise<SessionResponse[]> => {
  const response = await fetch(`${API_BASE}/sessions`);

  if (!response.ok) {
    throw new Error('Failed to load sessions');
  }

  return response.json();
};

export const deleteSession = async (sessionId: string): Promise<void> => {
  const response = await fetch(`${API_BASE}/session/${sessionId}`, {
    method: 'DELETE'
  });

  if (!response.ok) {
    throw new Error('Failed to delete session');
  }
};

export const getChatHistory = async (sessionId: string): Promise<HistoryItem[]> => {
  const response = await fetch(`${API_BASE}/history/${sessionId}`);

  if (!response.ok) {
    throw new Error('Failed to load chat history');
  }

  return response.json();
};

export const sendChatMessage = async (
  query: string,
  sessionId: string,
  history: Array<{ text: string; isUser: boolean }>
): Promise<ChatResponse> => {
  const historyItems = history.slice(-6, -1).map(m => ({
    role: m.isUser ? 'user' : 'assistant',
    content: m.text
  }));

  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      session_id: sessionId,
      history: historyItems
    })
  });

  if (!response.ok) {
    throw new Error('Failed to send message');
  }

  const data = await response.json();

  if (data.status !== 'success') {
    throw new Error(data.error || 'Failed to get response');
  }

  return data;
};
