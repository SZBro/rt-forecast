# Deploying rt-forecast to the server (#31)

How to set up, update and check the server, so either of us can redo it.
The server details (Linode, Ubuntu 24.04, address) are in `LOG.md` under
"Server setup" and in PR #16. Every file in `deploy/` says in its header
where it goes on the server.

Everything on the server is **simulation only**: it reads public Kalshi
market data and critic RSS feeds, and writes to its own SQLite database. It
has no Kalshi account, no keys and no order endpoints (CLAUDE.md rule 7).

## What runs where

| What | Where | Runs as | When (UTC) |
|---|---|---|---|
| Code | `/opt/rt-forecast` (a git checkout, `.venv` from `uv sync`) | `rt` | |
| Settings | `/opt/rt-forecast/.env` (never committed) | | |
| Database and raw responses | `/var/lib/rt-forecast/rt.db`, `/var/lib/rt-forecast/raw/` | `rt` | |
| Collector: Kalshi snapshots, then critic RSS | `rt-collect.timer` → `rt-collect-once` | `rt` | :00, :15, :30, :45 |
| Live predictions (#41, after the stack merges) | `rt-predict.timer` → `rt-predict-once` | `rt` | :05, :20, :35, :50 |
| Backup | `rt-backup.timer` → `/usr/local/bin/rt-backup` | `rt` | 10:40 daily |
| Security updates and reboot | unattended-upgrades | root | reboot at 11:00 if needed |

Commands below are run on the server over SSH (`ssh <you>@<server>`) unless
they say "on your PC". Anything that touches the project runs as `rt` from
`/opt/rt-forecast`, so it picks up `.env` and the files stay owned by `rt`.
This helper saves typing for the rest of the session:

```bash
rt() { sudo -u rt bash -c "cd /opt/rt-forecast && $*"; }
```

## 1. First-time setup (already done Nov 22; for a rebuild)

1. **Secure the box.** Create your sudo user with your SSH key, then install
   `deploy/ssh/00-hardening.conf` (key-only SSH, no root login) and
   `deploy/apt/52rt-forecast-autoreboot` (reboot for updates at 11:00 UTC).
   Turn on `ufw` with only rate-limited SSH allowed, and in the Linode panel
   turn on backups and the Shutdown Watchdog (so it powers back up).
   ```bash
   sudo apt install -y git sqlite3 rsync unattended-upgrades
   sudo ufw limit OpenSSH && sudo ufw enable
   sudo sshd -t && sudo systemctl reload ssh
   ```
2. **Project user, folders and code.**
   ```bash
   sudo useradd --system --create-home --shell /usr/sbin/nologin rt
   sudo mkdir -p /opt/rt-forecast /var/lib/rt-forecast /var/backups/rt-forecast
   sudo chown rt:rt /opt/rt-forecast /var/lib/rt-forecast /var/backups/rt-forecast
   sudo -u rt git clone https://github.com/SZBro/rt-forecast.git /opt/rt-forecast
   rt "uv sync --frozen --no-dev"     # needs uv installed system-wide (e.g. sudo pip install uv),
                                     # since rt cannot see a copy in your home folder
   ```
3. **Settings.** Copy `.env.example` to `/opt/rt-forecast/.env` (owner `rt`,
   mode 600) and set the server paths. No API keys are needed.
   ```
   RT_DB_PATH=/var/lib/rt-forecast/rt.db
   RT_RAW_DIR=/var/lib/rt-forecast/raw
   ```
4. **Database.** `rt ".venv/bin/rt-init-db"` creates the tables (and later
   adds any new ones; it never deletes data).
5. **Timers, backup and the query helper.**
   ```bash
   cd /opt/rt-forecast
   sudo cp deploy/systemd/rt-collect.{service,timer} deploy/systemd/rt-backup.{service,timer} /etc/systemd/system/
   sudo install -m 755 deploy/backup/rt-backup.sh /usr/local/bin/rt-backup
   sudo install -m 755 deploy/bin/rt-q /usr/local/bin/rt-q
   sudo systemctl daemon-reload
   sudo systemctl enable --now rt-collect.timer rt-backup.timer
   ```
6. Then do sections 3 and 5 below (history, then a health check).

## 2. Update the server to the latest `main`

Do this after a PR that changes code, dependencies, the schema or `deploy/`
merges. It takes a few minutes and is safe to repeat.

```bash
sudo systemctl start rt-backup.service             # a fresh backup first
rt "git fetch && git checkout main && git pull --ff-only"
rt "git log --oneline -1"                          # note the commit you deployed
rt "uv sync --frozen --no-dev"                     # new dependencies, if any
rt ".venv/bin/rt-init-db"                          # new tables/columns, if any
```

If anything in `deploy/` changed, copy that file to its place again (its
header says where) and run `sudo systemctl daemon-reload`. A running timer
picks up new code on its next tick; nothing needs restarting.

To undo a bad deploy: `rt "git checkout <previous commit>"`, then
`rt "uv sync --frozen --no-dev"`. The database is never rewritten by a
deploy, but if it was damaged, restore the latest copy from
`/var/backups/rt-forecast/db/` (stop the timers first).

## 3. Load the history (one-off, and after a rebuild)

The live forecast learns its base rate from the **settled training films in
the server's own database**, so the server needs Kalshi's history, not just
live snapshots. Run these in order; each one only adds rows and can be rerun.

```bash
rt ".venv/bin/rt-backfill-kalshi"          # all settled KXRT markets + candles (slow; polite delays)
rt ".venv/bin/rt-kalshi-titles"            # clean film titles per event
for y in 2024 2025 2026; do                # film metadata, for matching (optional for prior-only)
  rt ".venv/bin/rt-backfill-wikidata --year $y"
  rt ".venv/bin/rt-backfill-wikidata --year $y --credits-only"
done
rt ".venv/bin/rt-match-kalshi-films"       # link KXRT events to films
```

Check the row counts (read-only):

```bash
sudo -u rt sqlite3 -readonly /var/lib/rt-forecast/rt.db "
  SELECT 'markets', COUNT(*) FROM markets
  UNION ALL SELECT 'settled markets', COUNT(*) FROM markets WHERE result IS NOT NULL
  UNION ALL SELECT 'films (events)', COUNT(DISTINCT event_ticker) FROM markets
  UNION ALL SELECT 'price snapshots', COUNT(*) FROM price_snapshots
  UNION ALL SELECT 'matched to a film', COUNT(DISTINCT event_ticker) FROM markets WHERE film_id IS NOT NULL;"
rt ".venv/bin/rt-splits"                   # films per split: expect 58 train / 20 dev / 17 test, plus live
```

Compare the settled-market and split counts with our local database. They
should match for films settled before the backfill date.

## 4. Turn on live predictions (after #65 merges)

The live job uses the **frozen** gate (and optional calibrator) built on dev.
The JSON files live in `data/models/`, which is not in git, so copy them over.
The current frozen gate is `gate-v1-31307a3a`, with no calibrator (see
`docs/results.md`, section 7).

On your PC, from the repo folder:

```powershell
scp data/models/gates/gate-v1-31307a3a.json <you>@<server>:/tmp/
```

On the server:

```bash
sudo install -d -o rt -g rt /var/lib/rt-forecast/models/gates /var/lib/rt-forecast/models/calibrators
sudo install -o rt -g rt -m 644 /tmp/gate-v1-31307a3a.json /var/lib/rt-forecast/models/gates/
sha256sum /var/lib/rt-forecast/models/gates/gate-v1-31307a3a.json
#   must be 42181fd9af8b4f0c97bdf0622164a954289647fa30a0ce7c572843ddae8455a5
echo "RT_LIVE_GATE=gate-v1-31307a3a" | sudo -u rt tee -a /opt/rt-forecast/.env
cd /opt/rt-forecast
sudo cp deploy/systemd/rt-predict.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start rt-predict.service            # one pass now, to check it
journalctl -u rt-predict.service -n 20 --no-pager
sudo systemctl enable --now rt-predict.timer
```

The pass prints how many open markets it saw, how many decision points were
due, missed or gated. With the current gate every decision is logged as
`gated` and no simulated trade is made. That is expected.

## 5. Health check

```bash
systemctl list-timers 'rt-*'                       # next and last run of each timer
journalctl -u rt-collect.service -n 20 --no-pager  # last collector passes
rt-q passes                                        # snapshots per 15-minute pass
rt ".venv/bin/rt-collect-gaps --since $(date -u -d '-1 day' +%Y-%m-%dT%H:%M:%SZ)"  # exits 1 on a gap
ls -lt /var/backups/rt-forecast/db | head -3       # last nightly backups
sudo -u rt sqlite3 -readonly /var/lib/rt-forecast/rt.db \
  "SELECT as_of, model_version, gate_version, due, missed, trades, outcomes
   FROM live_passes ORDER BY id DESC LIMIT 5;"     # once live predictions are on
```

Healthy means: both timers ran in the last 15 minutes, `rt-collect-gaps`
finds no gap, last night's backup exists, and `live_passes` gets a row every
15 minutes.

## Checklist for #31

- [x] GitHub Action runs ruff and pytest on every PR (`.github/workflows/ci.yml`)
- [x] Deploy steps written down (this file)
- [ ] Deploy current `main` after the PR stack (#58 → #67) merges (section 2)
- [ ] Kalshi history backfill on the server, row counts checked (section 3)
- [ ] Live predictions on with the frozen gate (section 4), health check passes (section 5)
