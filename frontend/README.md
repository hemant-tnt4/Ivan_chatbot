# Ivan Chat Frontend

A minimal, reusable web chat interface for the Ivan AI Conversation Engine.

## Features

- Clean, responsive chat interface
- Multi-turn conversation support with session persistence
- Loading indicators and error handling
- New conversation functionality
- Professional design with Ivan branding
- Ready for WordPress embedding via iframe

## Local Development

### Prerequisites

- Backend running on `http://localhost:8001`
- Python 3.x (for serving static files)

### Running the Frontend

Option 1: Using Python's built-in HTTP server (recommended for development)
```bash
cd frontend
python -m http.server 8080
```

Then open: `http://localhost:8080`

Option 2: Using Node.js http-server (if you have Node.js installed)
```bash
cd frontend
npx http-server -p 8080
```

Then open: `http://localhost:8080`

## Configuration

The frontend can be configured via environment variables or by modifying the `CONFIG` object in `chat.js`:

- `API_URL`: The backend API endpoint (default: `/api/v1/chat` when served from same domain)
- `API_KEY`: Optional API key if authentication is enabled

To configure without modifying code, set `window.ENV_API_URL` and `window.ENV_API_KEY` before loading the script.

**Security Note**: For demo testing, the API key is included in `chat.js`. For production deployment, remove the hardcoded API key and either:
1. Use `IVAN_AUTH_DISABLED=true` in development only
2. Implement a server-side proxy that handles authentication
3. Use environment variables at build time to inject the key securely

## WordPress Integration

This frontend is designed to be embedded in WordPress via iframe:

```html
<iframe
    src="https://your-frontend-url.com"
    width="100%"
    height="600"
    frameborder="0"
    style="border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"
></iframe>
```

### Responsive iframe sizing

For responsive sizing, consider using the following pattern:

```html
<div style="position: relative; width: 100%; height: 0; padding-bottom: 75%;">
    <iframe
        src="https://your-frontend-url.com"
        style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; border-radius: 12px;"
    ></iframe>
</div>
```

## Production Deployment

When deploying to production:

1. Update `CONFIG.API_URL` in `chat.js` to point to the production backend
2. If using authentication, configure `CONFIG.API_KEY` securely
3. Ensure the backend CORS configuration includes your frontend domain
4. Serve with HTTPS for security
5. Consider adding CSP headers for additional security

## File Structure

```
frontend/
├── index.html      # Main HTML structure
├── styles.css      # Responsive styling
├── chat.js         # API integration and state management
└── README.md       # This file
```

## Browser Compatibility

- Modern browsers (Chrome, Firefox, Safari, Edge)
- Requires ES6+ support (async/await, arrow functions, template literals)
