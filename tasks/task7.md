# Task 7: streaming build progress, backend
1. Add POST /api/generate/stream and /api/refine/stream using Server-Sent Events. Emit stage events: interpreting, querying_materials_project, building_lattice, applying_operations, validating, writing_poscar, then done (with the final result) or error. Include elapsed milliseconds per stage.
2. Keep the existing non-streaming endpoints and all existing tests.
3. Add offline tests that read the stream in DEV_MOCK mode. Run the full suite and report.
