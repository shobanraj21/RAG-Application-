import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import InputArea from './components/InputArea';
import { Session, Message } from './types';
import { createSession, deleteSession, loadSessions, getChatHistory, sendChatMessage } from './api/chatService';

const App: React.FC = () => {
  const [sessions, setSessions] = useState<Record<string, Session>>({});
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  // Load sessions from DB on mount
  useEffect(() => {
    const initSessions = async () => {
      try {
        const loadedSessions = await loadSessions();
        const sessionsMap: Record<string, Session> = {};
        
        for (const session of loadedSessions) {
          sessionsMap[session.session_id] = {
            name: session.name,
            time: session.created_at,
            messages: []
          };
        }
        
        setSessions(sessionsMap);
        
        if (loadedSessions.length > 0) {
          const firstId = loadedSessions[0].session_id;
          setActiveSessionId(firstId);
          await loadChatHistory(firstId);
        }
      } catch (error) {
        console.error('Error loading sessions:', error);
      }
    };

    initSessions();
  }, []);

  const loadChatHistory = async (sessionId: string) => {
    try {
      const history = await getChatHistory(sessionId);
      setSessions(prev => ({
        ...prev,
        [sessionId]: {
          ...prev[sessionId],
          messages: history.map(item => ({
            text: item.content,
            isUser: item.role === 'user'
          }))
        }
      }));
    } catch (error) {
      console.error('Error loading history:', error);
    }
  };

  const handleCreateSession = async () => {
    try {
      const newSession = await createSession();
      const num = Object.keys(sessions).length + 1;
      
      setSessions(prev => ({
        ...prev,
        [newSession.session_id]: {
          name: `Chat ${num}`,
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          messages: []
        }
      }));
      
      setActiveSessionId(newSession.session_id);
    } catch (error) {
      console.error('Error creating session:', error);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await deleteSession(sessionId);
      setSessions(prev => {
        const updated = { ...prev };
        delete updated[sessionId];
        return updated;
      });
      
      if (activeSessionId === sessionId) {
        const remainingIds = Object.keys(sessions).filter(id => id !== sessionId);
        setActiveSessionId(remainingIds.length > 0 ? remainingIds[0] : null);
      }
    } catch (error) {
      console.error('Error deleting session:', error);
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    setActiveSessionId(sessionId);
    await loadChatHistory(sessionId);
  };

  const handleSendMessage = async (query: string) => {
    if (!activeSessionId) return;

    // Add user message immediately
    setSessions(prev => ({
      ...prev,
      [activeSessionId]: {
        ...prev[activeSessionId],
        messages: [...prev[activeSessionId].messages, { text: query, isUser: true }]
      }
    }));

    setIsLoading(true);
    try {
      const response = await sendChatMessage(query, activeSessionId, sessions[activeSessionId].messages);
      
      setSessions(prev => ({
        ...prev,
        [activeSessionId]: {
          ...prev[activeSessionId],
          messages: [...prev[activeSessionId].messages, { text: response.response, isUser: false }]
        }
      }));
    } catch (error) {
      const errorMsg = error instanceof Error ? error.message : 'Error sending message';
      setSessions(prev => ({
        ...prev,
        [activeSessionId]: {
          ...prev[activeSessionId],
          messages: [...prev[activeSessionId].messages, { text: `Error: ${errorMsg}`, isUser: false }]
        }
      }));
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onCreateSession={handleCreateSession}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
      />
      <div className="main">
        <div className="chat-header">
          <h1>Cholabot</h1>
          <span className="session-badge">
            {activeSessionId ? `Session: ${activeSessionId.slice(0, 8)}...` : 'No session'}
          </span>
        </div>
        <ChatArea
          messages={activeSessionId ? sessions[activeSessionId]?.messages || [] : []}
          isLoading={isLoading}
          hasActiveSession={!!activeSessionId}
        />
        <InputArea onSendMessage={handleSendMessage} isLoading={isLoading} />
      </div>
    </div>
  );
};

export default App;
