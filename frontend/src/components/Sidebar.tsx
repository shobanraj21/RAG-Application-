import React from 'react';
import { Session } from '../types';

interface SidebarProps {
  sessions: Record<string, Session>;
  activeSessionId: string | null;
  onCreateSession: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
}

const Sidebar: React.FC<SidebarProps> = ({
  sessions,
  activeSessionId,
  onCreateSession,
  onSelectSession,
  onDeleteSession
}) => {
  const handleDeleteClick = (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    onDeleteSession(id);
  };

  return (
    <div className="sidebar">
      <div className="sidebar-header">Cholabot</div>
      <button className="new-session-btn" onClick={onCreateSession}>
        ＋ New Chat
      </button>
      <div className="session-list">
        {Object.entries(sessions)
          .reverse()
          .map(([id, session]) => (
            <div
              key={id}
              className={`session-item ${id === activeSessionId ? 'active' : ''}`}
              onClick={() => onSelectSession(id)}
            >
              <span className="session-name">{session.name}</span>
              <span className="session-time">{session.time}</span>
              <button
                className="delete-btn"
                onClick={(e) => handleDeleteClick(e, id)}
              >
                ✕
              </button>
            </div>
          ))}
      </div>
    </div>
  );
};

export default Sidebar;
