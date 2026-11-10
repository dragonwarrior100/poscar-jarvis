# Task 6: iterative chat sessions, frontend (needs task5 done)
1. Add a prominent NEW CHAT button. Keep session state in the client: current intent, a transcript of user messages and JARVIS replies, and version chips (v1, v2, ...) that reload an earlier version. Undo reverts to the previous version on the client.
2. Submitting text in an active session calls /api/refine with the previous intent; with no session it calls /api/generate. The history list groups builds by chat. NEW CHAT clears the session.
3. Keep the existing dark cyan/teal monospace style. Run: cd frontend && npm run build, and report any errors.
