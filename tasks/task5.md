# Task 5: iterative chat sessions, backend
Goal: the user builds a material, then refines it ("make it 4x4", "add a sulfur vacancy", "remove the vacancy", "strain it 2% biaxial") and it stays on the same material until a new chat starts.
1. Add POST /api/refine taking {text, previous_intent}. The interpret prompt gets the previous intent JSON and returns the FULL updated intent plus a short "changes" list.
2. Semantics: a new supercell, strain or slab operation REPLACES the existing one of that type; "add X" appends; "remove X" deletes. Keep the same random seed across refinements so a vacancy stays on the same site unless the user says "reroll". If the user names a different material, return a clarifying question telling them to start a new chat.
3. The deterministic fast path must not trigger while a session is active.
4. Add canned DEV_MOCK refinements and offline tests for each behavior. Run the full suite and report.
