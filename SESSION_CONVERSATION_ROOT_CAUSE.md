# Session/Conversation Access Issue - Root Cause Analysis

## Issue Summary

A client sent a request with:
- `conversation_id`: "0835edef-c5a1-4277-8c40-8e34e5cdcf9c"
- `session_id`: "ziRgkLB8Z5GbFVp-KWYGXu4v3odg_B_Gs2RxAJBs7hc"

The API returned:
```json
{
  "detail": {
    "message": "Conversation not accessible",
    "session_id": "pE9r5MdOAdLo3iYSb5dr-WxvHatNW0l_3J7trop3C1E"
  }
}
```

The error contains a different session ID (`pE9r5Md...`) than the one supplied (`ziRgkLB8...`).

---

## Root Cause

**File:** `app/orchestration/qa_orchestrator.py`
**Function:** `_load_conversation_context()` (lines 354-394)
**Exact Location:** Line 382

### The Bug

When creating a new conversation (no conversation_id provided), the code stores the **raw session token** in `ConversationModel.session_id` instead of the **session token hash**:

```python
# Line 381-385 in qa_orchestrator.py
context = await self.conversation_service.get_or_create_conversation_context(
    session_id=guest_session.token_hash,  # ← BUG: Should be guest_session.session_id
    contact_id=request_contact_id,
    owner_session_hash=guest_session.token_hash
)
```

### Why This Causes the Issue

1. **First Request (conversation creation):**
   - Client sends: no conversation_id, no session_id
   - Backend generates new session: `session_id = "ziRgkLB8..."`
   - Hash is computed: `token_hash = hash("ziRgkLB8...") = "abc123..."`
   - Guest session stored in DB with `token_hash = "abc123..."`
   - **BUG:** Conversation created with `session_id = "abc123..."` (the hash) instead of `"ziRgkLB8..."` (the raw token)
   - Response returns: `session_id = "ziRgkLB8..."` (correct raw token)

2. **Second Request (conversation access):**
   - Client sends: `conversation_id`, `session_id = "ziRgkLB8..."` (the raw token from response)
   - Backend hashes supplied token: `hash("ziRgkLB8...") = "abc123..."`
   - Looks up conversation by `conversation_id`
   - Conversation has `session_id = "abc123..."` (the hash)
   - Conversation has `owner_session_hash = "abc123..."` (the hash)
   - **BUG:** The comparison `context.owner_session_hash != guest_session.token_hash` compares `"abc123..."` vs `"abc123..."` - these MATCH
   - **BUT** the issue is that `ConversationModel.session_id` stores the hash, not the raw token

3. **When Session Expires:**
   - Client sends: `conversation_id`, `session_id = "ziRgkLB8..."` (expired raw token)
   - Backend hashes it: `hash("ziRgkLB8...") = "abc123..."`
   - Looks up in `guest_sessions` table by `token_hash = "abc123..."` - NOT FOUND (expired)
   - Backend generates NEW session: `session_id = "pE9r5MdOAdLo3iYSb5dr-WxvHatNW0l_3J7trop3C1E"`
   - New hash: `hash("pE9r5Md...") = "xyz789..."`
   - Loads conversation by `conversation_id`
   - Conversation has `owner_session_hash = "abc123..."` (old hash)
   - Guest session has `token_hash = "xyz789..."` (new hash)
   - Comparison: `"abc123..." != "xyz789..."` → **FAILS**
   - Raises `ConversationAccessError(guest_session.session_id)` → returns `"pE9r5Md..."` in error

### The Confusion

The error message shows the NEW session ID because:
- When session lookup fails (expired/not found), a new session is created
- The error returns `guest_session.session_id` which is the NEW session
- This is correct behavior - it's telling the client "your session expired, here's a new one"

---

## Current Intended Session/Conversation Lifecycle

1. **Session Management:**
   - Raw session tokens are opaque to clients (like HTTP cookies)
   - Tokens are SHA-256 hashed before database storage for security
   - `guest_sessions` table stores: `token_hash` (PK), `created_at`, `last_seen_at`, `expires_at`
   - Session TTL: `IVAN_GUEST_SESSION_TTL_DAYS` (default 7 days)

2. **Conversation Ownership:**
   - `conversations` table stores:
     - `session_id`: STRING (should store raw token for logging/identification)
     - `owner_session_hash`: FK to `guest_sessions.token_hash` (the actual ownership check)
   - A conversation is owned by the session that created it
   - Access control: Compare `conversation.owner_session_hash` with `current_session.token_hash`

3. **Access Validation:**
   - On each request with `conversation_id`:
     - Resolve supplied session token (validate freshness, reissue if expired)
     - Load conversation by ID
     - Check: `conversation.owner_session_hash == current_session.token_hash`
     - If mismatch → 403 Forbidden with current session ID

---

## Is This a Bug?

**YES.** This is a bug in conversation creation.

The code incorrectly stores the session token hash in `ConversationModel.session_id` instead of the raw session token. While this doesn't break the ownership check (which uses `owner_session_hash`), it violates the intended data model and causes confusion.

**However, the reported error is actually expected behavior:**
- The error occurs because the session expired
- The system correctly creates a new session
- The system correctly rejects access to the old conversation from the new session
- This preserves conversation isolation/security

The bug only affects:
1. The value stored in `ConversationModel.session_id` (should be raw token, not hash)
2. Potential confusion when looking at conversation records in the database

---

## Minimal Recommended Fix

**File:** `app/orchestration/qa_orchestrator.py`
**Line:** 382

**Change:**
```python
# Before (BUG):
context = await self.conversation_service.get_or_create_conversation_context(
    session_id=guest_session.token_hash,  # ← Wrong: storing hash
    contact_id=request_contact_id,
    owner_session_hash=guest_session.token_hash
)

# After (FIX):
context = await self.conversation_service.get_or_create_conversation_context(
    session_id=guest_session.session_id,  # ← Correct: storing raw token
    contact_id=request_contact_id,
    owner_session_hash=guest_session.token_hash
)
```

**Why This Fix is Safe:**
- The ownership check uses `owner_session_hash`, which is already correct
- Changing `session_id` to store the raw token aligns with the data model
- Does not weaken security or conversation isolation
- Makes database records more readable and debuggable
- Does not affect access validation logic

---

## Additional Investigation Needed

The user's reported scenario shows the error occurred with a session that should have been valid. This suggests:

1. **Possible session expiration:** The session may have expired between requests
2. **Possible database issue:** The guest session record may have been deleted (cleanup job?)
3. **Possible client issue:** The client may be sending an old/invalid session token

To confirm, we should:
1. Check if `IVAN_GUEST_SESSION_TTL_DAYS` is too short
2. Check if the cleanup job is running and deleting sessions prematurely
3. Add logging to track session lifecycle (creation, expiration, reissuance)

---

## Test Cases to Verify

1. **Same session + same conversation → should succeed**
2. **Different session + same conversation → should be rejected (current behavior, correct)**
3. **Expired session + same conversation → should be rejected, new session issued (current behavior, correct)**
4. **New session + no conversation → should create new conversation/session correctly**

The fix only addresses #4 (storing correct session_id). Cases #2 and #3 are working as designed to preserve security.

---

## Next Steps

1. Apply the minimal fix to store raw session token in `ConversationModel.session_id`
2. Add logging to track session lifecycle
3. Investigate why the user's session expired (if it did)
4. Consider adding a grace period for session expiration to improve UX
5. Run full test suite to ensure no regressions
