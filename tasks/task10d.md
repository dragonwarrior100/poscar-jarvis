cat > tasks/task10d.md << 'EOF'

\# Task 10d: the missing task 10 tests

Write backend/tests/test\_geom.py. Reference ranges come from the spec, NOT from what the code prints.

1\. Fixtures: 2H-MoS2 bulk = 2 layers x 3 atoms, thickness 3.0 to 3.3, vdW plane gap 2.8 to 3.2. MoS2 monolayer = 1 layer, vacuum within 0.01 of 30 minus thickness. Graphite = 2 layers x 2, flat, spacing 3.30 to 3.40. Bi2Se3 = 3 layers x 5, thickness 6.7 to 7.2, vdW gap 2.4 to 2.8. Black P = 2 layers x 4, thickness 2.0 to 2.3, normal along b.

2\. Independent vacuum check (project atoms onto the surface normal, largest gap with wrap-around) agrees with geom.measure\_vacuum within 0.01 A on every 2D fixture and on a tilted slab; measure\_vacuum never returns more than the cell height.

3\. Mutation tests: move one S atom into the Mo plane (E001 overlap); halve the vacuum (image distance falls); merge two layers (layer count changes); shift one atom 3 A away from its layer (layer integrity fails).

4\. Run the full suite and report the final pytest line and the new test count.

EOF

