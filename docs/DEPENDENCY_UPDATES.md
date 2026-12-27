# Dependency updates

How we keep libraries and images current without pulling in broken or
compromised releases.

| What | How it is found | When |
|---|---|---|
| Known vulnerability | Dependabot security update, and the daily `Security scan` workflow | As soon as a fix is released |
| Minor and patch release | One Dependabot pull request per component | Mondays, for releases at least 7 days old |
| Major release | One Dependabot pull request per package | At least 30 days after the release (7 for images and actions) |
| Simulators (`kernel-sim/requirements.txt`) | Vulnerability scan only | By hand; an update can change results |

Nothing is merged automatically. CI must pass, then Izumi approves and merges.

Security updates need **Dependabot alerts** and **Dependabot security updates**
in the repository settings (admin). Until both are on, the daily scan is the only
warning, and someone has to prepare the fix by hand.

## Every week

1. Open the Dependabot pull requests. CI builds the images and runs the tests.
2. Read the release notes in the pull request for the packages you know to be
   sensitive: Django, PyJWT, cryptography, Keycloak, JupyterHub, fastmcp.
3. Merge, or close with `@dependabot ignore this major version` if we do not want
   that major version.
4. Look at the `Security scan` workflow. It fails when a pinned dependency has a
   known vulnerability; the details are in the Security tab. If there is no fix
   yet, add the finding to `osv-scanner.toml` with a reason and an end date.

CI does not build the Lab image, open a browser, or start Keycloak. For changes to
`Dockerfile.nest`, `requirements-kernel.txt`, JupyterHub or Keycloak, run the
checks in [Check](#3-check) locally before merging.

## Every three months

Dependabot does not propose these, so check them by hand:

- Python (backend, MCP), Ubuntu and nginx base images; the PostgreSQL major version
- the next Django long-term support release
- the JupyterHub major version: change the tag in `neuroworkflow/Dockerfile` and
  `jupyterhub` in `requirements-kernel.txt` together
- Node.js in `Dockerfile.nest` (`setup_24.x`)
- Keycloak: confirm that Dependabot follows its `26.x.y-z` tags
- `kernel-sim/requirements.txt`: rerun the reference models after a change

## Update production

Merging does not change the server. Suggested limits: 7 days for critical and high
vulnerabilities, otherwise once a month. Rebuild monthly even if nothing was
merged, because the base images and the indirect dependencies of the Lab image
receive fixes only through a rebuild.

Run everything in `gui/` on the server, with:

```bash
dc() { docker compose -f docker-compose.yml -f docker-compose.prod.yml "$@"; }
```

### 1. Keep the current images and data

```bash
for i in backend frontend mcp jupyterhub; do
  docker tag "neuro-workflow-${i}:latest" "neuro-workflow-${i}:previous"
done
docker tag nest-jupyterlab:latest nest-jupyterlab:previous
dc exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > ~/app-db-$(date +%F).sql
dc exec -T keycloak-db pg_dump -U keycloak keycloak > ~/keycloak-db-$(date +%F).sql
dc cp jupyterhub:/srv/jupyterhub/jupyterhub.sqlite ~/jupyterhub-$(date +%F).sqlite
```

The dumps contain user data. Keep them off shared folders and delete them once the
update has settled.

### 2. Build and replace

```bash
git pull
dc build --pull backend frontend mcp jupyterhub
dc up -d --no-deps backend frontend mcp
```

- Replacing the backend empties its ssh-agent. Unlock the Slurm key again
  (`deployment/compute_server/README.md`, step C).
- Replacing the Hub stops running Labs. Tell the users first, then run
  `dc up -d --no-deps jupyterhub`.
- For Keycloak and PostgreSQL patches: `dc pull db keycloak-db keycloak`, then
  `dc up -d`. This interrupts sign-in.
- **Never run `docker compose down -v`.** It deletes the databases.

Lab image, when `Dockerfile.nest` or a requirement file changed, and monthly:

```bash
cd workflow_backend/django-project/neuroworkflow
docker build --pull --platform linux/amd64 -t nest-jupyterlab -f Dockerfile.nest .
```

`--pull` refreshes only the base image. Add `--no-cache` for the monthly rebuild;
otherwise Docker reuses the old package layers. NEST, HDF5 and MRtrix3 are compiled
from source, so plan for a long build. Labs use the new image after a restart.

### 3. Check

- Sign in, open a workflow, change it and save it.
- Run a workflow that uses NEST and one that uses TVB.
- Open JupyterLab inside the application, and send the notebook agent a message.
- Scan the images. This also covers system packages and indirect dependencies,
  which the daily scan cannot see:

```bash
for i in neuro-workflow-backend neuro-workflow-frontend neuro-workflow-mcp \
         neuro-workflow-jupyterhub nest-jupyterlab; do
  docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
    -v trivy-cache:/root/.cache aquasec/trivy:0.77.0 \
    image --scanners vuln --severity HIGH,CRITICAL --ignore-unfixed "${i}:latest"
done
```

Findings in the copies bundled with pip or setuptools (`_vendor`) do not affect the
running application.

### 4. Go back

```bash
docker tag neuro-workflow-backend:previous neuro-workflow-backend:latest
dc up -d --no-deps --no-build backend
```

Use the same commands for the other services. The backend mounts its source from
the checkout, so also check out the previous commit. If the update ran a database
migration (Django, Keycloak or JupyterHub), restore the matching backup as well.
