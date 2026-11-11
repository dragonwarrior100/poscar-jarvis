cat >> tasks/task10b.md << 'EOF'



Finding from the user's run: almost all 64 failures and 38 errors come from ONE missing name, app.validate.\_vacuum\_gap\_along\_c (removed in task 10, still called elsewhere). Fix:

1\. grep every caller (builder.py and tests). Replace each with app.geom.measure\_vacuum, getting the normal from app.geom (layer normal or c\_star\_normal). Do NOT re-add the old function.

2\. Also remove the old \_layer\_count and \_LAYER\_BUCKET\_ANG in builder.py and use app.geom.layer\_stats.

3\. If a test asserts a number that only the old method produced (for example a vacuum or layer count that differs under the new measuring), stop and tell the user. Do not edit the number.

4\. Run the full suite. Expected: zero failures, count above 404.

EOF

