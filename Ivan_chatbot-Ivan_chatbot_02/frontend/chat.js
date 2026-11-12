// Configuration - can be overridden via environment or build process
const CONFIG = {
    // Use proxy endpoint which adds API key server-side
    API_URL: window.ENV_API_URL || '/api/v1/chat/proxy',
    // Streaming SSE endpoint for real-time token rendering (<1s latency)
    STREAM_URL: window.ENV_STREAM_URL || '/api/v1/chat/stream',
    // Optional API key if calling direct without proxy
    API_KEY: ''
};

// State management
let conversationId = null;
let sessionId = null;
let isRequestPending = false;

// DOM elements
const messageInput = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const chatMessages = document.getElementById('chatMessages');
const loadingIndicator = document.getElementById('loadingIndicator');
const errorMessage = document.getElementById('errorMessage');
const newConversationBtn = document.getElementById('newConversationBtn');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    autoResizeTextarea();
});

function setupEventListeners() {
    sendBtn.addEventListener('click', sendMessage);
    messageInput.addEventListener('keydown', handleKeyDown);
    newConversationBtn.addEventListener('click', startNewConversation);
    messageInput.addEventListener('input', autoResizeTextarea);
}

function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
}

function autoResizeTextarea() {
    messageInput.style.height = 'auto';
    messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + 'px';
}

// Extract contact ID dynamically from URL parameters (?ctr=, ?contact_id=, ?contactId=)
function getContactId() {
    const params = new URLSearchParams(window.location.search);
    return params.get('ctr') || params.get('contact_id') || params.get('contactId') || null;
}

async function sendMessage() {
    const message = messageInput.value.trim();

    if (!message || isRequestPending) {
        return;
    }

    // Clear input and reset height
    messageInput.value = '';
    messageInput.style.height = 'auto';

    // Add user message to chat
    addMessage(message, 'user');

    // Set loading state
    isRequestPending = true;
    sendBtn.disabled = true;
    loadingIndicator.style.display = 'flex';
    hideError();

    const contactId = getContactId();

    try {
        // Construct streaming query parameters
        const params = new URLSearchParams({ question: message });
        if (conversationId) params.append('conversation_id', conversationId);
        if (sessionId) params.append('session_id', sessionId);
        if (contactId) params.append('contact_id', contactId);
        if (CONFIG.API_KEY) params.append('api_key', CONFIG.API_KEY);

        const streamUrl = `${CONFIG.STREAM_URL}?${params.toString()}`;

        const response = await fetch(streamUrl, {
            method: 'GET',
            headers: {
                'Accept': 'text/event-stream'
            }
        });

        if (!response.ok) {
            throw new Error(`HTTP stream error! status: ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        let streamedAnswer = '';
        let contentDiv = null;
        let hasReceivedFirstToken = false;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop(); // Retain remainder for the next chunk

            for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed || !trimmed.startsWith('data:')) continue;
                const jsonStr = trimmed.replace(/^data:\s*/, '');
                if (jsonStr === '[DONE]') continue;

                try {
                    const event = JSON.parse(jsonStr);

                    if (event.type === 'token') {
                        if (!hasReceivedFirstToken) {
                            hasReceivedFirstToken = true;
                            // Hide loading spinner instantly on first token (<1s TTFT)
                            loadingIndicator.style.display = 'none';

                            const messageDiv = document.createElement('div');
                            messageDiv.className = 'message assistant';
                            contentDiv = document.createElement('div');
                            contentDiv.className = 'message-content';
                            messageDiv.appendChild(contentDiv);
                            chatMessages.appendChild(messageDiv);
                        }

                        streamedAnswer += event.token;
                        contentDiv.innerHTML = formatMessage(streamedAnswer);
                        chatMessages.scrollTop = chatMessages.scrollHeight;

                    } else if (event.type === 'done') {
                        if (event.conversation_id) {
                            conversationId = event.conversation_id;
                        }
                        if (event.session_id) {
                            sessionId = event.session_id;
                        }
                        // Handle case where response arrived without incremental tokens
                        if (!hasReceivedFirstToken && event.answer) {
                            hasReceivedFirstToken = true;
                            loadingIndicator.style.display = 'none';
                            addMessage(event.answer, 'assistant');
                        }
                    } else if (event.type === 'error') {
                        console.error('Stream error message:', event.message);
                        showError(event.message || 'An error occurred while processing your request.');
                    }
                } catch (parseError) {
                    console.error('Error parsing SSE data:', parseError, jsonStr);
                }
            }
        }

        if (!hasReceivedFirstToken) {
            throw new Error('No tokens received from stream');
        }

    } catch (streamError) {
        console.warn('Streaming failed, falling back to unary chat API:', streamError);
        try {
            const payload = {
                question: message,
                conversation_id: conversationId,
                session_id: sessionId
            };
            if (contactId) {
                payload.contact_id = contactId;
            }

            const response = await fetch(CONFIG.API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();

            if (data.conversation_id) {
                conversationId = data.conversation_id;
            }
            if (data.session_id) {
                sessionId = data.session_id;
            }

            if (data.status === 'pipeline_error') {
                showError('An error occurred while processing your request. Please try again.');
                console.error('Pipeline error:', data);
            } else if (data.answer) {
                addMessage(data.answer, 'assistant');
            } else {
                showError('Response validation failed. Please try again.');
            }

        } catch (fallbackError) {
            console.error('Error in unary fallback:', fallbackError);
            showError('Failed to connect to the server. Please check your connection and try again.');
        }
    } finally {
        isRequestPending = false;
        sendBtn.disabled = false;
        loadingIndicator.style.display = 'none';
        messageInput.focus();
    }
}

function addMessage(content, type) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    // Parse markdown-like formatting (basic)
    const formattedContent = formatMessage(content);
    contentDiv.innerHTML = formattedContent;

    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);

    // Scroll to bottom
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function formatMessage(text) {
    if (!text) return '';

    const lines = text.split(/\r?\n/);
    const result = [];
    let listType = null;
    let paragraphLines = [];

    const closeList = () => {
        if (listType) {
            result.push(`</${listType}>`);
            listType = null;
        }
    };

    const flushParagraph = () => {
        if (paragraphLines.length) {
            const formattedLines = paragraphLines.map(line => renderInlineMarkdown(escapeHtml(line)));
            result.push(`<p>${formattedLines.join('<br>')}</p>`);
            paragraphLines = [];
        }
    };

    const openList = type => {
        if (listType !== type) {
            closeList();
            result.push(`<${type}>`);
            listType = type;
        }
    };

    for (let i = 0; i < lines.length; i++) {
        const sourceLine = lines[i];
        const rawLine = sourceLine.trim();
        if (!rawLine) {
            flushParagraph();
            let nextContentIndex = i + 1;
            while (nextContentIndex < lines.length && !lines[nextContentIndex].trim()) {
                nextContentIndex++;
            }
            const nextLine = (lines[nextContentIndex] || '').trim();
            const nextListType = /^[-*]\s+/.test(nextLine)
                ? 'ul'
                : /^\d+\.[ \t]+/.test(nextLine)
                    ? 'ol'
                    : null;
            if (!listType || nextListType !== listType) {
                closeList();
            }
            continue;
        }

        // Markdown ATX headings are valid with up to three leading spaces.
        // Requiring whitespace after the marker avoids treating hashes in
        // ordinary text or URL fragments as headings.
        const headingMatch = sourceLine.match(/^ {0,3}(#{1,3})[ \t]+(.+?)\s*#*\s*$/);
        if (headingMatch) {
            flushParagraph();
            closeList();
            const level = headingMatch[1].length;
            const headingText = renderInlineMarkdown(escapeHtml(headingMatch[2].trim()));
            result.push(`<h${level}>${headingText}</h${level}>`);
            continue;
        }

        // Check for unordered and ordered list items.
        const listMatch = rawLine.match(/^[-*]\s+(.+)$/);
        const orderedListMatch = rawLine.match(/^\d+\.[ \t]+(.+)$/);
        if (listMatch || orderedListMatch) {
            flushParagraph();
            const type = orderedListMatch ? 'ol' : 'ul';
            const itemText = orderedListMatch ? orderedListMatch[1] : listMatch[1];
            openList(type);
            result.push(`<li>${renderInlineMarkdown(escapeHtml(itemText))}</li>`);
            continue;
        }

        closeList();
        paragraphLines.push(rawLine);
    }

    flushParagraph();
    closeList();

    return result.join('');
}

function escapeHtml(text) {
    if (!text) return '';
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function sanitizeUrl(url) {
    if (!url) return null;
    const trimmed = url.trim();
    // Only allow http and https protocols to prevent javascript: or data: injection
    try {
        const parsed = new URL(trimmed);
        if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
            return parsed.href;
        }
    } catch {
        if (/^https?:\/\//i.test(trimmed)) {
            return trimmed;
        }
    }
    return null;
}

function renderInlineMarkdown(escapedText) {
    const tokens = [];

    // 1. Protect inline code spans: `code`
    let processed = escapedText.replace(/`([^`\n]+)`/g, (match, codeContent) => {
        const token = `@@@TOKEN_${tokens.length}@@@`;
        tokens.push(`<code>${codeContent}</code>`);
        return token;
    });

    // 2. Convert markdown links: [text](url) with support for spacing and optional titles (including HTML-escaped quotes)
    processed = processed.replace(/\[([^\]]+)\]\s*\(\s*(https?:\/\/[^\s\)\"']+)(?:\s+(?:&quot;|&#039;|["'])[\s\S]*?(?:&quot;|&#039;|["']))?\s*\)/g, (match, anchorText, rawUrl) => {
        const decodedUrl = rawUrl.replace(/&amp;/g, '&');
        const safeUrl = sanitizeUrl(decodedUrl);
        if (safeUrl) {
            const escapedSafeUrl = escapeHtml(safeUrl);
            let displayText = anchorText;
            if (/^https?:\/\//i.test(anchorText.trim())) {
                if (/nav\.ac/i.test(anchorText)) {
                    displayText = anchorText;
                } else if (/youtube\.com|youtu\.be/i.test(safeUrl)) {
                    displayText = 'Watch on YouTube';
                } else if (/nav\.ac/i.test(safeUrl)) {
                    displayText = safeUrl;
                } else {
                    try {
                        displayText = new URL(safeUrl).hostname.replace(/^www\./, '');
                    } catch {
                        displayText = 'Visit Link';
                    }
                }
            }
            const token = `@@@TOKEN_${tokens.length}@@@`;
            tokens.push(`<a href="${escapedSafeUrl}" target="_blank" rel="noopener noreferrer">${displayText}</a>`);
            return token;
        }
        return match;
    });

    // 3. Convert markdown autolinks: <https://url> (which became &lt;https://url&gt; after escapeHtml)
    processed = processed.replace(/&lt;(https?:\/\/[^\s&<>"']+)&gt;/g, (match, rawUrl) => {
        const decodedUrl = rawUrl.replace(/&amp;/g, '&');
        const safeUrl = sanitizeUrl(decodedUrl);
        if (safeUrl) {
            const escapedSafeUrl = escapeHtml(safeUrl);
            const token = `@@@TOKEN_${tokens.length}@@@`;
            tokens.push(`<a href="${escapedSafeUrl}" target="_blank" rel="noopener noreferrer">${escapedSafeUrl}</a>`);
            return token;
        }
        return match;
    });

    // 4. Convert standalone raw URLs (not inside markdown link tokens)
    processed = processed.replace(/(^|[\s(])(https?:\/\/[^\s)<>"']+)/g, (match, prefix, rawUrl) => {
        // Strip trailing punctuation so sentence-ending periods/commas don't break the URL
        const punctMatch = rawUrl.match(/([.,;:!?]+)$/);
        let trailingPunct = '';
        let cleanUrl = rawUrl;
        if (punctMatch) {
            trailingPunct = punctMatch[1];
            cleanUrl = rawUrl.slice(0, -trailingPunct.length);
        }
        const decodedUrl = cleanUrl.replace(/&amp;/g, '&');
        const safeUrl = sanitizeUrl(decodedUrl);
        if (safeUrl) {
            const escapedSafeUrl = escapeHtml(safeUrl);
            const token = `@@@TOKEN_${tokens.length}@@@`;
            tokens.push(`<a href="${escapedSafeUrl}" target="_blank" rel="noopener noreferrer">${escapedSafeUrl}</a>`);
            return `${prefix}${token}${trailingPunct}`;
        }
        return match;
    });

    // 5. Convert ***bold italic*** text
    processed = processed.replace(/\*\*\*([^*\s](?:[\s\S]*?[^*\s])?)\*\*\*/g, '<strong><em>$1</em></strong>');

    // 6. Convert **bold** text
    processed = processed.replace(/\*\*([^*\s](?:[\s\S]*?[^*\s])?)\*\*/g, '<strong>$1</strong>');
    processed = processed.replace(/__([^_\s](?:[\s\S]*?[^_\s])?)__/g, '<strong>$1</strong>');

    // 7. Convert *italic* text (ensuring asterisks surrounded by whitespace like math '2 * 3' are not matched)
    processed = processed.replace(/(^|[^\w*])\*([^*\s](?:[\s\S]*?[^*\s])?)\*([^\w*]|$)/g, '$1<em>$2</em>$3');
    processed = processed.replace(/(^|[^\w_])_([^_\s](?:[\s\S]*?[^_\s])?)_([^\w_]|$)/g, '$1<em>$2</em>$3');

    // 8. Restore protected tokens
    for (let i = 0; i < tokens.length; i++) {
        processed = processed.replace(`@@@TOKEN_${i}@@@`, tokens[i]);
    }

    return processed;
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'flex';
}

function hideError() {
    errorMessage.style.display = 'none';
}

function startNewConversation() {
    // Clear conversation state
    conversationId = null;
    sessionId = null;

    // Clear chat messages
    chatMessages.innerHTML = '';

    // Add welcome message
    addMessage("I'm Ivan... Nav's Digi twin. What problem are you solving today? I'll work it with you so you can move faster.", 'assistant');

    // Hide any error messages
    hideError();

    // Focus input
    messageInput.focus();
}
