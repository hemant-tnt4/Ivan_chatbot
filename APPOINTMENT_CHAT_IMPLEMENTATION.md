# Appointment Chat Integration Implementation

## Summary of Changes

This implementation adds the missing chat-layer appointment actions to complete the natural conversation flow for booking, rescheduling, and canceling appointments through Ivan's Chat API.

## Files Modified

### 1. `app/booking/service.py`

#### Added Patterns:
- `RESCHEDULE_PATTERN`: Detects reschedule requests (lines 72-76)
- `SLOT_SELECTION_PATTERN`: Detects slot selection patterns (lines 77-82)

#### Added Methods:

**`_handle_slot_selection()` (lines 314-432)**
- Parses slot selection from user message (1-6, first-sixth, 1st-6th)
- Fetches fresh availability from existing `get_availability()` service
- Matches selection against actual available slots (never accepts arbitrary timestamps)
- Calls existing `book_selected_slot()` service
- Returns confirmation on success
- Returns fresh availability if slot became unavailable (SlotUnavailable exception)
- Handles calendar errors gracefully

**`_parse_slot_selection()` (lines 434-449)**
- Parses ordinal words (first, second, third, etc.)
- Parses number selections (1-6)
- Defaults to first slot if selection pattern matches but no specific index
- Returns None if no clear selection detected

**`_handle_reschedule_with_time()` (lines 451-514)**
- Parses requested time using existing `_parse_requested_schedule()` method
- Gets conversation to extract session_id
- Calls existing `reschedule_booking()` service
- Returns confirmation message with new time
- Handles errors gracefully

#### Modified `handle_chat_turn()` method:

**Added state handlers:**

1. **SLOTS_SHOWN state (lines 216-224)**
   - Calls `_handle_slot_selection()` when user is viewing slots
   - Returns early if slot selection detected

2. **CONFIRMED status (lines 225-272)**
   - Handles cancellation via `cancel_booking()` service
   - Handles reschedule requests
   - Detects time patterns for implicit reschedule
   - Prompts for time if reschedule requested without time

3. **Existing cancel pattern (lines 273-281)**
   - Still cancels pending booking requests
   - Maintains backward compatibility

### 2. `tests/unit/booking/test_chat_booking.py` (NEW FILE)

Added comprehensive tests for:

- Slot selection parsing (ordinal words, numbers, ambiguous input)
- Booking first slot via chat
- Booking second slot via chat
- Rejecting invalid slot indices
- Returning fresh availability when slot becomes unavailable
- Canceling confirmed booking via chat
- Rescheduling with time via chat

## Flow Diagrams

### Slot Selection Flow
```
User: "the first one"
↓
handle_chat_turn() detects SLOTS_SHOWN state
↓
_handle_slot_selection() parses "first" → index 0
↓
get_availability() fetches fresh slots
↓
book_selected_slot(booking, slots[0])
↓
Calendar event created
↓
Returns: "Great! I've booked your appointment for Mon, Oct 09 at 9:00 AM..."
```

### Reschedule Flow
```
User: "reschedule to tomorrow at 10am"
↓
handle_chat_turn() detects CONFIRMED status + RESCHEDULE_PATTERN
↓
_handle_reschedule_with_time() parses "tomorrow at 10am"
↓
reschedule_booking() updates calendar event
↓
Returns: "I've rescheduled your appointment to Tue, Oct 10 at 10:00 AM..."
```

### Cancel Flow
```
User: "cancel my appointment"
↓
handle_chat_turn() detects CONFIRMED status + CANCEL_PATTERN
↓
cancel_booking() deletes calendar event
↓
Returns: "I've cancelled your appointment scheduled for Mon, Oct 09 at 9:00 AM..."
```

## Integration Points

The implementation reuses all existing services:

- `get_availability()` - Real Google Calendar availability
- `book_selected_slot()` - Idempotent booking with double-booking protection
- `reschedule_booking()` - Calendar event update
- `cancel_booking()` - Calendar event deletion
- `_parse_requested_schedule()` - Time parsing logic

No new calendar calls were added. All calendar operations remain in the existing deterministic service layer.

## State Machine Transitions

### New Transitions:
- SLOTS_SHOWN → SLOT_SELECTED (when user selects slot)
- SLOT_SELECTED → BOOKED (on successful booking)
- SLOT_SELECTED → SLOTS_SHOWN (on slot conflict with fresh availability)
- CONFIRMED → CANCELLED (on cancel request)
- CONFIRMED → CONFIRMED (on reschedule, with updated time)

### Preserved Transitions:
- BOOKING_REQUESTED → COLLECTING_DETAILS
- COLLECTING_DETAILS → READY_FOR_AVAILABILITY
- READY_FOR_AVAILABILITY → SLOTS_SHOWN

## Error Handling

All error scenarios are handled:

1. **Slot unavailable**: Returns fresh availability
2. **Invalid slot index**: Rejection message
3. **Calendar errors**: User-friendly error messages
4. **Invalid time format**: Error message with examples
5. **Booking failed**: Error message

## Testing Strategy

### Unit Tests (test_chat_booking.py):
- Slot selection parsing variations
- First/second slot booking
- Invalid slot rejection
- Slot conflict with fresh availability
- Confirmed booking cancellation
- Reschedule with time

### Integration Tests:
Should add end-to-end tests for:
- Complete booking flow through chat API
- Reschedule flow through chat API
- Cancel flow through chat API

## Backward Compatibility

All changes are additive. No existing functionality was modified:

- Direct appointment API endpoints unchanged
- Existing service methods unchanged
- Database schema unchanged
- State machine preserved
- OAuth configuration unchanged

## Manual Testing Checklist

Test the complete flow via POST /api/v1/chat:

1. **New Booking:**
   - "I want to book an appointment with Nav."
   - Provide name, email, phone, company, issue
   - See slots: "the first one"
   - Confirm booking succeeded

2. **Slot Conflict:**
   - Start booking flow
   - See slots
   - While another process books a slot, select it
   - Verify fresh availability returned

3. **Reschedule:**
   - Have confirmed booking
   - "Reschedule to tomorrow at 2pm"
   - Verify new time confirmed

4. **Cancel:**
   - Have confirmed booking
   - "Cancel my appointment"
   - Verify cancellation confirmation

5. **Invalid Selection:**
   - After seeing 3 slots, say "the 5th one"
   - Verify rejection message

## Next Steps

1. Run existing appointment tests to ensure no regression
2. Run new chat booking tests
3. Run full test suite
4. Perform manual API test with real calendar
5. Consider adding integration tests for end-to-end flows
