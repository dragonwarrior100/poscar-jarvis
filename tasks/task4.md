# Task 4: faster deploy loop
1. In k8s/deployment.yaml and k8s/eval-job.yaml, use image ghcr.io/dragonwarrior100/poscar-jarvis:latest with imagePullPolicy: Always.
2. Create README.md (none exists) covering: what the app does, running locally with DEV_MOCK=1, tests, environment variables, and the update loop: git push, wait for the GitHub Actions build, then restart the pod; config-only changes need a ConfigMap edit plus a restart. State that the real Materials Project client and Voyager calls are only verified in the cluster.
3. Run the tests and report.
