# Ivan Chat Frontend Implementation

## Overview

A minimal, reusable web chat interface for the Ivan AI Conversation Engine, designed for demo testing and future WordPress integration.

## Implementation Summary

### Backend Changes

1. **CORS Middleware Added** (`app/main.py`)
   - Added `CORSMiddleware` to support browser-based frontend
   - Configured to allow origins from `ALLOWED_ORIGINS` environment variable
   - Falls back to wildcard (`*`) for development if not configured

2. **Static File Serving** (`app/main.py`)
   - Added static file mounting for the `frontend/` directory
   - Root path (`/`) now serves the chat interface
   - Frontend accessible at both `/` and `/static/`

### Frontend Structure

```
frontend/
├── index.html      # Main HTML structure with Ivan branding
├── styles.css      # Responsive CSS with mobile support
├── chat.js         # API integration and state management
└── README.md       # Frontend-specific documentation
```

### Frontend Features

- **Clean, professional design** with Ivan branding
- **Responsive layout** for desktop and mobile
- **Multi-turn conversation support** with session persistence
- **Loading indicators** during API requests
- **Error handling** for network failures and API errors
- **New conversation** functionality to reset session state
- **Enter-to-send** keyboard shortcut
- **Auto-resizing textarea** for message input
- **DEMO badge** clearly marking the testing-only nature

## Running the Application

### Local Development (Docker)

The frontend is now served directly by the FastAPI backend:

```bash
# Start the backend with frontend
docker-compose up -d --build

# Access the chat interface
# Open http://localhost:8001 in your browser
```

### Alternative: Standalone Frontend Server

If you prefer to run the frontend separately (for development):

```bash
cd frontend
python -m http.server 8080
```

Then update `CONFIG.API_URL` in `chat.js` to point to the backend:
```javascript
const CONFIG = {
    API_URL: 'http://localhost:8001/api/v1/chat',
    API_KEY: 'your-api-key'
};
```

## Verification Steps

### 1. Backend Verification

```bash
# Check if backend is running
curl http://localhost:8001/docs

# Test the chat endpoint with authentication
curl -X POST http://localhost:8001/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Ivan-API-Key: tyZtmgMqep_51KuyUOsHNyRN3Q1yA7ukYgQ-tdweiuo" \
  -d '{"question": "What is your name?"}'
```

Expected response:
```json
{
  "answer": "Hello! I'm Ivan, the digital twin of Nav Thethi...",
  "status": "success",
  "conversation_id": "...",
  "session_id": "..."
}
```

### 2. Frontend Verification

1. Open http://localhost:8001 in your browser
2. Verify the chat interface loads with Ivan branding
3. Check that the "DEMO — TESTING ONLY" badge is visible
4. Send a test message: "What is your name?"
5. Verify:
   - Loading indicator appears while waiting
   - Ivan's response is displayed
   - No errors in browser console
   - Response includes conversation and session IDs

### 3. Multi-turn Conversation Test

1. Send: "What services does TNT4 Inc offer?"
2. Send a follow-up: "Tell me more about the first service"
3. Verify:
   - The follow-up question shows contextual awareness
   - Conversation and session IDs are preserved across messages
   - New Conversation button resets the conversation

### 4. Error Handling Test

1. Stop the backend: `docker-compose down`
2. Try sending a message in the frontend
3. Verify:
   - Error message is displayed
   - User is informed of connection failure
   - Interface remains responsive

## API Integration Details

### Request Schema

```javascript
{
  question: string,           // Required: User's message
  conversation_id: string,    // Optional: UUID from previous response
  session_id: string,         // Optional: Session identifier
  contact_id: string,         // Optional: Contact identifier
  request_id: string,         // Optional: Request identifier
  metadata: object            // Optional: Additional metadata
}
```

### Response Schema

```javascript
{
  answer: string,             // Ivan's response
  status: string,             // "success", "validation_warning", "validation_failed", "pipeline_error"
  conversation_id: string,    // UUID for continuing conversation
  session_id: string,         // Session identifier
  validation_status: object,  // Validation results
  request_id: string,         // Request identifier
  metadata: object           // Pipeline metadata
}
```

### State Management

The frontend maintains:
- `conversationId`: UUID returned by backend, sent with subsequent messages
- `sessionId`: Session identifier for guest sessions
- `isRequestPending`: Prevents duplicate submissions

## Security Considerations

### Current Implementation (Demo Mode)

- API key is hardcoded in `chat.js` for demo testing
- Authentication is required but key is exposed in client-side code
- Suitable for internal demo testing only

### Production Recommendations

For production deployment:

1. **Remove hardcoded API key** from `chat.js`
2. **Use environment variables** at build time to inject configuration
3. **Implement server-side proxy** to handle authentication
4. **Configure CORS** to allow only specific origins
5. **Use HTTPS** for all communications
6. **Add CSP headers** for additional security
7. **Consider rate limiting** on the backend

### Authentication Options

**Option 1: Disable Auth (Development Only)**
```bash
# Set in .env
IVAN_AUTH_DISABLED=true
ENVIRONMENT=development
```

**Option 2: Server-Side Proxy**
Create a lightweight proxy endpoint that:
- Receives requests from frontend without auth
- Adds API key server-side
- Forwards to backend
- Returns response to frontend

**Option 3: Build-Time Configuration**
Use a build process to inject environment variables:
```javascript
const CONFIG = {
    API_URL: process.env.API_URL || '/api/v1/chat',
    API_KEY: process.env.API_KEY || ''
};
```

## Troubleshooting

### Frontend won't load

- Check that Docker containers are running: `docker ps`
- Verify backend logs: `docker logs ai_engine_app`
- Check port 8001 is not in use

### API requests fail with 401 Unauthorized

- Verify API key in `chat.js` matches backend configuration
- Check `IVAN_AUTH_DISABLED` setting in `.env`
- Ensure `X-Ivan-API-Key` header is being sent

### CORS errors in browser console

- Check backend CORS configuration in `app/main.py`
- Verify `ALLOWED_ORIGINS` in `.env` includes your frontend URL
- For local development, wildcard (`*`) should work

### Conversation state not persisting

- Check browser console for JavaScript errors
- Verify `conversation_id` and `session_id` are being saved
- Ensure backend is returning these fields in responses

## Next Steps

1. **Deploy to staging environment** for remote testing
2. **Configure HTTPS** for secure communication
3. **Set up proper authentication** for production
4. **Test WordPress iframe embedding**
5. **Configure allowed origins** for CORS in staging/production
