import React, { useState, useRef } from 'react';

interface InputAreaProps {
  onSendMessage: (message: string) => void;
  isLoading: boolean;
}

const InputArea: React.FC<InputAreaProps> = ({ onSendMessage, isLoading }) => {
  const [query, setQuery] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const handleSend = () => {
    if (query.trim() && !isLoading) {
      onSendMessage(query);
      setQuery('');
      inputRef.current?.focus();
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !isLoading) {
      handleSend();
    }
  };

  return (
    <div className="input-area">
      <input
        ref={inputRef}
        type="text"
        placeholder="Ask your question..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyPress={handleKeyPress}
        disabled={isLoading}
        autoComplete="off"
      />
      <button
        className="send-btn"
        onClick={handleSend}
        disabled={isLoading || !query.trim()}
      >
        ➤
      </button>
    </div>
  );
};

export default InputArea;
