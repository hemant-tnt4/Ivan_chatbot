#!/bin/bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Ivan-API-Key: tyZtmgMqep_51KuyUOsHNyRN3Q1yA7ukYgQ-tdweiuo" \
  -d @/tmp/chat_request.json
