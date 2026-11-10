# Task 23: persistence (chats, versions and builds survive refresh and restarts)
Dispatch the backend items to @backend-coder and the frontend items to @frontend-coder (frontend-coder cannot run commands; the user runs npm run build). Independent of tasks 10 to 22.

## Problem
Chat sessions, version chips and the history list live only in React state, so a browser refresh wipes them. Built POSCARs may also vanish after a pod restart.

## Frontend items
1. Persist the whole workspace to IndexedDB (small helper or the idb-keyval package, declared in package.json): chats (id, title, created time), each chat's transcript, version list (intent, result summary, job id, POSCAR text and CIF text) and the active chat and version. Save with a short debounce after every change. Keep tiny settings (voice, rate, pitch, mute) in localStorage as now.
2. Restore on load. Do not persist in-flight streams or the build animation state. A schema version field plus a migration hook. Corrupt or unreadable data: keep a backup copy under another key, start empty and show a notice. Never crash.
3. Limits: keep at most 50 chats and 200 versions per chat, evicting the oldest with a visible notice. Show storage used in the settings dropdown. Ask for navigator.storage.persist().
4. Detect whether storage works (write and read a test key). If not, for example when the app is embedded in the portal frame, show a banner: "History can't be saved in this view. Open the app in its own tab."
5. Export and import: download all chats or one chat as JSON, and import it back (merge, never overwrite silently). A "download all POSCARs in this chat" zip.
6. CLEAR HISTORY asks for confirmation. Chats get editable titles, and rename and delete work.

## Backend items
1. Every build result (POSCAR, CIF, facts, checks, strain, assumptions, seed) is written to storage under the job id (S3 prefix, with the in-memory fallback). Add GET /api/jobs/{job_id} returning the stored result, and make /api/download/{job_id} read from storage, not only memory, so downloads work after a pod restart and across the 2 uvicorn workers.
2. Static serving: index.html is sent with Cache-Control: no-cache, hashed assets under /assets with a long max-age and immutable. This also stops stale pages after a deploy.
3. Storage tests use a temp-directory backend through the existing storage interface (no new test dependency, no network).

## Acceptance
- Backend tests: a stored job is retrievable by id after the in-memory cache is cleared; download works for a stored job; response headers for index.html and assets as above.
- Manual checklist for the user (report that you cannot run it): build two chats with refinements, refresh, everything is back including the active version; NEW CHAT, then refresh; export, clear history, import, everything returns; corrupt the stored data by hand, the app starts empty with a notice; open in the portal frame and see the banner or working history.

Standard footer: run cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q and cd frontend && npm run build. Any new dependency goes in pyproject.toml or package.json. Report files changed, test count, and the output.
