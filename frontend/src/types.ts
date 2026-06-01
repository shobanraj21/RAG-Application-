export interface Message {
  text: string;
  isUser: boolean;
}

export interface Session {
  name: string;
  time: string;
  messages: Message[];
}

export interface ChatResponse {
  status: string;
  response: string;
  status_code: number;
  session_id: string;
}

export interface HistoryItem {
  role: 'user' | 'assistant';
  content: string;
}
