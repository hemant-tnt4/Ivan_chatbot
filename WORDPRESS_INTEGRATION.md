# WordPress Integration Guide

## Overview

The Ivan chat frontend is designed to be easily embedded into WordPress pages via iframe. This approach provides:

- **Complete isolation** from WordPress theme conflicts
- **No WordPress plugin dependencies**
- **Easy deployment and updates**
- **Responsive design** that works in iframe contexts
- **Separate hosting** for better performance and security

## Deployment Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   WordPress     │     │  Ivan Frontend  │     │  Ivan Backend   │
│   (Staging)     │────▶│  (Static Files) │────▶│  (FastAPI)      │
│                 │     │  HTTPS Server   │     │  Port 8001      │
└─────────────────┘     └─────────────────┘     └─────────────────┘
       │                       │                       │
       │  iframe embed         │  API calls            │  RAG Pipeline
       └───────────────────────┴───────────────────────┘
```

## Step 1: Deploy the Frontend

### Option A: Static Hosting Services (Recommended for Staging)

Deploy the `frontend/` directory to any static hosting service:

**Netlify**
```bash
# Install Netlify CLI
npm install -g netlify-cli

# Deploy
cd frontend
netlify deploy --prod
```

**Vercel**
```bash
# Install Vercel CLI
npm install -g vercel

# Deploy
cd frontend
vercel --prod
```

**GitHub Pages**
```bash
# Push frontend to a GitHub repository
# Enable GitHub Pages in repository settings
# Frontend will be available at: https://username.github.io/repo-name
```

**AWS S3 + CloudFront**
```bash
# Upload frontend/ to S3 bucket
# Configure CloudFront distribution
# Enable HTTPS with ACM certificate
```

### Option B: Traditional Web Server

Deploy to any web server with HTTPS:

**Nginx**
```nginx
server {
    listen 443 ssl http2;
    server_name chat.yourdomain.com;

    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;

    root /var/www/ivan-chat/frontend;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }
}
```

**Apache**
```apache
<VirtualHost *:443>
    ServerName chat.yourdomain.com
    DocumentRoot /var/www/ivan-chat/frontend

    SSLEngine on
    SSLCertificateFile /path/to/cert.pem
    SSLCertificateKeyFile /path/to/key.pem

    <Directory /var/www/ivan-chat/frontend>
        Options Indexes FollowSymLinks
        AllowOverride All
        Require all granted
    </Directory>
</VirtualHost>
```

## Step 2: Configure the Frontend

Before deploying, update `frontend/chat.js` configuration:

```javascript
const CONFIG = {
    // Backend API URL (use production URL)
    API_URL: 'https://api.yourdomain.com/api/v1/chat',
    // API key (use environment variable in production)
    API_KEY: window.ENV_API_KEY || '' // Remove hardcoded key
};
```

**Important**: For production, remove the hardcoded API key and use one of these approaches:

1. **Build-time injection** (recommended)
   ```javascript
   const CONFIG = {
       API_URL: process.env.IVAN_API_URL || '/api/v1/chat',
       API_KEY: process.env.IVAN_API_KEY || ''
   };
   ```

2. **Server-side proxy** (most secure)
   - Create a proxy endpoint on your frontend hosting
   - Proxy adds API key server-side
   - Frontend calls proxy without authentication

## Step 3: Configure Backend CORS

Update the backend `.env` file to allow the frontend domain:

```bash
# Add your frontend domain to allowed origins
ALLOWED_ORIGINS=https://chat.yourdomain.com,https://staging.yourdomain.com
```

If using multiple domains:
```bash
ALLOWED_ORIGINS=https://chat.yourdomain.com,https://www.chat.yourdomain.com,https://staging.yourdomain.com
```

**Restart the backend** after changing CORS configuration:
```bash
docker-compose restart app
```

## Step 4: Embed in WordPress

### Basic Iframe Embed

Add this HTML to any WordPress page (using Custom HTML block):

```html
<iframe
    src="https://chat.yourdomain.com"
    width="100%"
    height="600"
    frameborder="0"
    style="border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"
></iframe>
```

### Responsive Iframe (Recommended)

For responsive sizing that adapts to different screen sizes:

```html
<div style="position: relative; width: 100%; max-width: 600px; margin: 0 auto;">
    <div style="position: relative; width: 100%; height: 0; padding-bottom: 125%;">
        <iframe
            src="https://chat.yourdomain.com"
            style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"
            allow="clipboard-write"
        ></iframe>
    </div>
</div>
```

### Full-Width Chat

For a full-width chat experience:

```html
<div style="width: 100%; max-width: 100%;">
    <iframe
        src="https://chat.yourdomain.com"
        style="width: 100%; height: 700px; border: none; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"
        allow="clipboard-write"
    ></iframe>
</div>
```

### WordPress Page Template

For a dedicated chat page, create a custom page template:

```php
<?php
/*
Template Name: Ivan Chat
*/

get_header();
?>

<div class="ivan-chat-container">
    <div style="position: relative; width: 100%; max-width: 600px; margin: 40px auto;">
        <div style="position: relative; width: 100%; height: 0; padding-bottom: 125%;">
            <iframe
                src="https://chat.yourdomain.com"
                style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"
                allow="clipboard-write"
            ></iframe>
        </div>
    </div>
</div>

<?php
get_footer();
```

## Step 5: WordPress Configuration

### Content Security Policy (CSP)

If your WordPress site has CSP headers, ensure they allow the iframe:

```http
Content-Security-Policy: frame-src 'self' https://chat.yourdomain.com;
```

### Iframe Security Attributes

For additional security, add these attributes to the iframe:

```html
<iframe
    src="https://chat.yourdomain.com"
    sandbox="allow-scripts allow-same-origin allow-forms allow-popups"
    allow="clipboard-write"
    referrerpolicy="no-referrer-when-downgrade"
></iframe>
```

**Sandbox options explained:**
- `allow-scripts`: Required for JavaScript to run
- `allow-same-origin`: Required for API calls to work
- `allow-forms`: Required for form submissions
- `allow-popups`: Required if backend opens any popups

## Remote Testing Setup

For Nav to test the chat remotely:

### 1. Backend Deployment

Deploy the backend to a staging environment:

```bash
# Update docker-compose.yml for production/staging
# Change port mapping to expose properly
# Configure environment variables for staging

# Deploy to cloud (AWS, GCP, Azure, or VPS)
# Ensure HTTPS is configured
# Configure firewall to allow API access
```

### 2. Frontend Deployment

Deploy frontend as described in Step 1 above.

### 3. Required Environment Variables

**Backend (.env):**
```bash
ENVIRONMENT=staging
OPENROUTER_API_KEY=your-production-key
IVAN_API_KEY=your-production-api-key
IVAN_AUTH_DISABLED=false
ALLOWED_ORIGINS=https://chat.yourdomain.com
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db
```

**Frontend (chat.js):**
```javascript
const CONFIG = {
    API_URL: 'https://api.yourdomain.com/api/v1/chat',
    API_KEY: 'your-production-api-key' // Or use proxy
};
```

### 4. Access Control

Implement one of these approaches:

**Option A: IP Whitelist**
```bash
# Configure firewall or Nginx to allow only specific IPs
# Or implement in FastAPI middleware
```

**Option B: Basic Auth on Frontend**
```bash
# Add HTTP Basic Auth to frontend hosting
# Nav enters username/password to access chat
```

**Option C: WordPress Page Protection**
```bash
# Use WordPress password protection on the chat page
# Or use a membership plugin
```

## Testing Checklist

Before giving Nav access:

- [ ] Backend deployed with HTTPS
- [ ] Frontend deployed with HTTPS
- [ ] CORS configured with frontend domain
- [ ] API authentication working
- [ ] Test chat message sends successfully
- [ ] Test multi-turn conversation works
- [ ] Test new conversation button works
- [ ] Test on mobile device
- [ ] Test in different browsers (Chrome, Firefox, Safari)
- [ ] Verify error handling works
- [ ] Check console for JavaScript errors
- [ ] Verify API key is not exposed in browser (if using proxy)
- [ ] Confirm access control is in place
- [ ] Document URL and access credentials for Nav

## Troubleshooting WordPress Integration

### Iframe shows blank or refuses to load

**Check:**
- Frontend URL is accessible directly in browser
- HTTPS is properly configured on frontend
- No mixed content errors (HTTP on HTTPS page)
- Browser console for errors

**Fix:**
- Ensure both WordPress and frontend use HTTPS
- Check browser console for specific errors
- Verify CSP headers allow the iframe

### API calls fail from within iframe

**Check:**
- CORS configuration on backend includes frontend domain
- API URL in chat.js is correct
- API key is properly configured
- Network tab in browser dev tools shows the requests

**Fix:**
- Update ALLOWED_ORIGINS in backend .env
- Restart backend after CORS changes
- Verify API key is being sent in headers

### Chat interface looks wrong in iframe

**Check:**
- Iframe height is sufficient
- CSS is loading properly
- Responsive styles are working

**Fix:**
- Increase iframe height
- Use responsive iframe sizing approach
- Check frontend CSS is being loaded

### Performance issues

**Check:**
- Backend response times
- Frontend hosting performance
- Network latency

**Fix:**
- Optimize backend queries
- Use CDN for frontend static files
- Consider caching strategies

## Security Best Practices

1. **Always use HTTPS** for both frontend and backend
2. **Remove hardcoded API keys** from frontend code
3. **Use server-side proxy** for authentication in production
4. **Configure CORS** to allow only specific origins
5. **Implement rate limiting** on the backend
6. **Monitor logs** for suspicious activity
7. **Keep dependencies updated**
8. **Use CSP headers** on both frontend and WordPress
9. **Implement access control** for the demo interface
10. **Regular security audits** before production use

## Production Deployment Considerations

Before moving to production:

1. **Authentication**: Implement proper authentication (OAuth, JWT, or session-based)
2. **Authorization**: Add user-specific access controls
3. **Audit Logging**: Log all chat interactions for compliance
4. **Data Privacy**: Ensure GDPR/CCPA compliance if handling personal data
5. **Backup Strategy**: Regular backups of conversation data
6. **Monitoring**: Set up uptime and performance monitoring
7. **Error Tracking**: Integrate error tracking (Sentry, etc.)
8. **Load Testing**: Test with expected user load
9. **Disaster Recovery**: Plan for backend failures
10. **Documentation**: Maintain deployment and runbooks

## Alternative: WordPress Plugin (Future)

If iframe embedding is not suitable, consider developing a WordPress plugin:

- Create a custom WordPress plugin
- Use WordPress REST API for backend communication
- Integrate with WordPress user system
- Leverage WordPress authentication
- More complex but more integrated

This is **not recommended** for the current demo/testing phase but could be considered for full production integration later.
