import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import EmbedChatWidget from './pages/EmbedChatWidget.jsx'
import './index.css'

const params = new URLSearchParams(window.location.search)
const isEmbed =
  window.location.pathname === '/embed' || params.get('embed') === '1'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    {isEmbed ? <EmbedChatWidget /> : <App />}
  </React.StrictMode>
)
