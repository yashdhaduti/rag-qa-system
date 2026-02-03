import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE = '/api';

function App() {
  const [sessionId] = useState(() => `session-${Date.now()}`);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [healthStatus, setHealthStatus] = useState(null);
  const [k, setK] = useState(4);
  const [maxHistoryTurns, setMaxHistoryTurns] = useState(6);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  useEffect(() => {
    checkHealth();
  }, []);

  const checkHealth = async () => {
    try {
      const response = await axios.get(`${API_BASE}/health`);
      setHealthStatus(response.data);
    } catch (error) {
      setHealthStatus({ status: 'error', error: error.message });
    }
  };

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!question.trim() || loading) return;

    setMessages(prev => [...prev, { role: 'user', content: question }]);
    setQuestion('');
    setLoading(true);

    try {
      const response = await axios.post(`${API_BASE}/ask`, {
        session_id: sessionId,
        question: question.trim(),
        k,
        max_history_turns: maxHistoryTurns
      });

      setMessages(prev => [...prev, { role: 'assistant', content: response.data.answer }]);
    } catch (error) {
      setMessages(prev => [...prev, {
        role: 'error',
        content: error.response?.data?.detail || error.message
      }]);
    }
    setLoading(false);
  };

  const handleReset = async () => {
    try {
      await axios.post(`${API_BASE}/reset`, { session_id: sessionId });
      setMessages([]);
    } catch (error) {
      console.error('Reset failed:', error);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>RAG QA System</h1>
        <div className="health-status">
          {healthStatus?.status === 'ok' ? (
            <span className="status-ok">
              Ready | {healthStatus.chunks} chunks | {healthStatus.vectors} vectors
            </span>
          ) : (
            <span className="status-error">
              {healthStatus?.status === 'error' ? 'Error: ' + healthStatus.error : 'Not Ready'}
            </span>
          )}
        </div>
      </header>

      <div className="chat-container">
        <div className="messages">
          {messages.length === 0 && (
            <div className="welcome-message">
              <h2>Welcome to the RAG QA System!</h2>
              <p>Ask any question about your indexed documents.</p>
            </div>
          )}
          {messages.map((msg, idx) => (
            <div key={idx} className={`message message-${msg.role}`}>
              <div className="message-label">
                {msg.role === 'user' ? 'You' : msg.role === 'assistant' ? 'Assistant' : 'Error'}
              </div>
              <div className="message-content">{msg.content}</div>
            </div>
          ))}
          {loading && (
            <div className="message message-assistant">
              <div className="message-label">Assistant</div>
              <div className="message-content typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="input-container">
          <div className="settings">
            <label>
              Top K:
              <input
                type="number"
                min="1"
                max="20"
                value={k}
                onChange={(e) => setK(parseInt(e.target.value) || 2)}
              />
            </label>
            <label>
              History Turns:
              <input
                type="number"
                min="0"
                max="30"
                value={maxHistoryTurns}
                onChange={(e) => setMaxHistoryTurns(parseInt(e.target.value) || 6)}
              />
            </label>
            <button onClick={handleReset} className="reset-button" disabled={loading}>
              Clear History
            </button>
          </div>

          <form onSubmit={handleAsk} className="input-form">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question..."
              disabled={loading || healthStatus?.status !== 'ok'}
              className="question-input"
            />
            <button
              type="submit"
              disabled={loading || !question.trim() || healthStatus?.status !== 'ok'}
              className="send-button"
            >
              {loading ? 'Sending...' : 'Send'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}

export default App;
