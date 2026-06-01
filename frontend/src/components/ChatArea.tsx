import React, { useEffect, useRef } from 'react';
import Message from './Message';
import { Message as MessageType } from '../types';

interface ChatAreaProps {
  messages: MessageType[];
  isLoading: boolean;
  hasActiveSession: boolean;
}

const ChatArea: React.FC<ChatAreaProps> = ({ messages, isLoading, hasActiveSession }) => {
  const chatEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  if (!hasActiveSession) {
    return (
      <div className="chat-area">
        <div className="empty-state">
          <h2>👋 Welcome!</h2>
          <p>Create a new chat or select a session</p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-area">
      {messages.length === 0 ? (
        <div className="empty-state">
          <h2>💬 New Chat</h2>
          <p>Ask me anything about Cholamandalam</p>
        </div>
      ) : (
        <>
          {messages.map((msg, idx) => (
            <Message key={idx} message={msg} />
          ))}
          {isLoading && (
            <div className="message bot">
              <div className="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </>
      )}
    </div>
  );
};

export default ChatArea;
