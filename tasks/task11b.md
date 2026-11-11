# Task 11b: wire extract_layers into the builder (needs 11a)
builder.py is about 1300 lines. NEVER read the whole file: use grep -n to find resolve_source and build, then read only those functions with sed -n ranges.
Read tasks/task11.md items 2 to 4. When the request says monolayer, bilayer or N-layer (or the name is graphene), resolve the bulk source, then call geom.extract_layers. If the source is already one 2D layer, only set the vacuum. A structure with no layered component returns a clarifying question suggesting a slab. A bare formula without "monolayer" stays bulk.
Tests: monkeypatch the Materials Project client to return the 2H-MoS2 bulk fixture with Mo swapped for W. Then "monolayer of WS2" must return 3 atoms, "4x4x1 monolayer of WS2" 48 atoms, graphene 2 atoms flat, and a bare "WS2" stays the 6-atom bulk. Measured facts and assumptions report layers, thickness and vacuum from geom only.
Run the full suite and report the final pytest line.
