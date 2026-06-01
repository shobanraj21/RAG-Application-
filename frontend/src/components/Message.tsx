import React from 'react';
import { Message as MessageType } from '../types';

interface MessageProps {
  message: MessageType;
}

const Message: React.FC<MessageProps> = ({ message }) => {
  const renderContent = (text: string, isUser: boolean): React.ReactNode => {
    if (isUser) {
      return escapeHtml(text);
    }
    return renderMarkdown(text);
  };

  const escapeHtml = (text: string): string => {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  };

  const renderMarkdown = (text: string): React.ReactNode => {
    // Escape HTML first
    const div = document.createElement('div');
    div.textContent = text;
    let html = div.innerHTML;

    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    // Italic
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    // Bullet lines starting with - or *
    html = html.replace(/^[ \t]*[-•][ \t]+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
    // Line breaks
    html = html.replace(/\n/g, '<br>');

    return <div dangerouslySetInnerHTML={{ __html: html }} />;
  };

  return (
    <div className={`message ${message.isUser ? 'user' : 'bot'}`}>
      <div className="message-content">
        {renderContent(message.text, message.isUser)}
      </div>
    </div>
  );
};

export default Message;
