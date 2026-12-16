"""
AWS Lambda Handler for Paper Trader
-----------------------------------
Entry point for Lambda invocations.
Downloads data from S3, runs trading, uploads results to S3 AND commits to GitHub.

IMPORTANT: 
- Lambda's /var/task is read-only. All data goes to /tmp/data/
- Dashboard reads from GitHub repo, so we must commit changes
- S3 is backup/source of truth for market.db
"""

import os
import csv
import json
import boto3
import shutil
import base64
import sqlite3
import urllib.request
import urllib.error
from datetime import datetime
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

# Pacific timezone for consistent date handling
PT = ZoneInfo('America/Los_Angeles')

def pt_now():
    """Current time in Pacific."""
    return datetime.now(PT)

# S3 client
s3 = boto3.client('s3')

# Configuration from environment variables
BUCKET_NAME = os.environ.get('S3_BUCKET', 'paper-trader-data-pat0216')
GITHUB_PAT = os.environ.get('GITHUB_PAT', '')
GITHUB_REPO = 'PAT0216/paper-trader'


def get_strategy_from_event(event):
    """Get strategy from EventBridge event input, fallback to env var.
    
    EventBridge sends: {"strategy": "momentum"}
    """
    if event and isinstance(event, dict):
        if 'strategy' in event:
            return event['strategy']
    return os.environ.get('STRATEGY', 'momentum')

# Lambda-specific paths (must use /tmp for write access)
TMP_DATA_DIR = '/tmp/data'
TMP_DB_PATH = f'{TMP_DATA_DIR}/market.db'
TMP_LEDGER_DIR = f'{TMP_DATA_DIR}/ledgers'
TMP_SNAPSHOT_DIR = f'{TMP_DATA_DIR}/snapshots'


def setup_tmp_dirs():
    """Create directory structure in /tmp"""
    for d in [TMP_DATA_DIR, TMP_LEDGER_DIR, TMP_SNAPSHOT_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"Created /tmp/data structure")


def cleanup_tmp():
    """Clean up /tmp to handle Lambda warm container reuse"""
    if os.path.exists(TMP_DATA_DIR):
        shutil.rmtree(TMP_DATA_DIR)
    print("Cleaned up /tmp/data")


def download_from_s3(strategy: str):
    """Download market.db and ledgers from S3 to /tmp/data/. Fails fast if market.db is missing."""
    try:
        s3.download_file(BUCKET_NAME, 'market.db', TMP_DB_PATH)
        print(f"Downloaded market.db from S3 to {TMP_DB_PATH}")
    except Exception as e:
        raise RuntimeError(f"Fatal: could not download market.db from S3 ({BUCKET_NAME}): {e}") from e
    
    # Download S&P 500 ticker list (prevents Wikipedia fetch timeout)
    try:
        tickers_path = f'{TMP_DATA_DIR}/sp500_tickers.txt'
        s3.download_file(BUCKET_NAME, 'sp500_tickers.txt', tickers_path)
        print("Downloaded sp500_tickers.txt from S3")
    except Exception as e:
        print(f"Warning: No sp500_tickers.txt in S3: {e}")
    
    try:
        ledger_key = f'ledgers/ledger_{strategy}.csv'
        ledger_path = f'{TMP_LEDGER_DIR}/ledger_{strategy}.csv'
        s3.download_file(BUCKET_NAME, ledger_key, ledger_path)
        print("Downloaded ledger from S3")
    except Exception as e:
        print(f"Warning: No ledger in S3 (first run?): {e}")
    
    # Download snapshot for consolidated update
    try:
        snapshot_key = f'snapshots/{strategy}.json'
        snapshot_path = f'{TMP_SNAPSHOT_DIR}/{strategy}.json'
        s3.download_file(BUCKET_NAME, snapshot_key, snapshot_path)
        print("Downloaded snapshot from S3")
    except Exception as e:
        print(f"Warning: No snapshot in S3 (first run?): {e}")


def upload_to_s3(strategy: str):
    """Upload per-strategy results back to S3 (backup)."""
    # Upload ledger
    ledger_path = f'{TMP_LEDGER_DIR}/ledger_{strategy}.csv'
    if os.path.exists(ledger_path):
        s3.upload_file(ledger_path, BUCKET_NAME, f'ledgers/ledger_{strategy}.csv')
        print(f"Uploaded ledger to S3")
    
    # Upload snapshot
    snapshot_path = f'{TMP_SNAPSHOT_DIR}/{strategy}.json'
    if os.path.exists(snapshot_path):
        s3.upload_file(snapshot_path, BUCKET_NAME, f'snapshots/{strategy}.json')
        print(f"Uploaded snapshot to S3")


def download_from_github(strategy: str):
    """Download ledger and portfolio_snapshot from GitHub (source of truth).
    
    This ensures we don't overwrite existing data when S3 is empty/stale.
    GitHub is the source of truth for ledgers, S3 is just a backup.
    """
    if not GITHUB_PAT:
        print("No GITHUB_PAT, skipping GitHub download")
        return
    
    headers = {
        'Authorization': f'token {GITHUB_PAT}',
        'Accept': 'application/vnd.github.v3.raw',  # Get raw file content
        'User-Agent': 'paper-trader-lambda'
    }
    
    files_to_download = [
        (f'data/ledgers/ledger_{strategy}.csv', f'{TMP_LEDGER_DIR}/ledger_{strategy}.csv'),
        ('data/portfolio_snapshot.json', f'{TMP_DATA_DIR}/portfolio_snapshot.json'),
    ]
    
    for repo_path, local_path in files_to_download:
        try:
            url = f'https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_path}'
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
                with open(local_path, 'wb') as f:
                    f.write(content)
                print(f"Downloaded {repo_path} from GitHub")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"{repo_path} not found in GitHub (first run?)")
            else:
                raise RuntimeError(f"Fatal: GitHub download failed for {repo_path} (HTTP {e.code}): {e}") from e
        except Exception as e:
            raise RuntimeError(f"Fatal: GitHub download failed for {repo_path}: {e}") from e


# ============ GitHub API Functions ============

def _github_api_request(url: str, method: str, data: dict = None):
    """Make GitHub API request."""
    headers = {
        'Authorization': f'token {GITHUB_PAT}',
        'Accept': 'application/vnd.github.v3+json',
        'Content-Type': 'application/json',
        'User-Agent': 'paper-trader-lambda'
    }
    
    req = urllib.request.Request(url, method=method, headers=headers)
    if data:
        req.data = json.dumps(data).encode('utf-8')
    
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode('utf-8').strip()
            return json.loads(body) if body else {'status': resp.status}
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None  # File doesn't exist
        raise


def trigger_snapshot_workflow(workflow_file: str = 'snapshot_update.yml', ref: str = 'main') -> bool:
    """
    Dispatch snapshot_update.yml via GitHub Actions workflow_dispatch API.

    Fails gracefully (logs warning, returns False) if GITHUB_PAT is missing or
    lacks workflow dispatch permissions, since snapshot_update.yml retains a
    scheduled fallback cron.
    """
    if not GITHUB_PAT:
        print("Skipping snapshot workflow dispatch: GITHUB_PAT not configured")
        return False

    api_url = f'https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{workflow_file}/dispatches'
    try:
        _github_api_request(api_url, 'POST', {'ref': ref})
        print(f"Dispatched GitHub workflow {workflow_file} on ref={ref}")
        return True
    except Exception as e:
        print(f"Warning: could not dispatch {workflow_file} (fallback cron will handle it): {e}")
        return False


def get_latest_market_db_date(db_path: str) -> Optional[str]:
    """Return latest YYYY-MM-DD bar date present in SQLite price_data table."""
    if not os.path.exists(db_path):
        return None
    try:
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT MAX(date) FROM price_data").fetchone()
            if row and row[0]:
                return str(row[0])[:10]
    except Exception as e:
        print(f"Warning: could not read MAX(date) from {db_path}: {e}")
    return None


def get_latest_ledger_value_date(ledger_path: str) -> Optional[str]:
    """Return latest YYYY-MM-DD date recorded on a PORTFOLIO,VALUE row in ledger CSV."""
    if not os.path.exists(ledger_path):
        return None
    latest = None
    try:
        with open(ledger_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (
                    str(row.get('ticker', '')).strip().upper() == 'PORTFOLIO'
                    and str(row.get('action', '')).strip().upper() == 'VALUE'
                ):
                    dt = str(row.get('date', '')).strip()[:10]
                    if dt and (latest is None or dt > latest):
                        latest = dt
    except Exception as e:
        print(f"Warning: could not inspect ledger {ledger_path}: {e}")
    return latest


def is_market_db_stale_for_ledger(
    db_latest_date: Optional[str],
    ledger_latest_date: Optional[str],
) -> Tuple[bool, str]:
    """
    Determine whether market.db has a newer trading bar than what the ledger
    has already processed. Prevents trading on stale prior-day/Friday bars or
    re-trading on market holidays.
    """
    if not db_latest_date:
        return True, "market.db contains no price_data rows"
    if ledger_latest_date and db_latest_date <= ledger_latest_date:
        return (
            True,
            f"market.db latest bar ({db_latest_date}) is already recorded in ledger ({ledger_latest_date})",
        )
    return (
        False,
        f"fresh market bar available: market.db={db_latest_date}, ledger={ledger_latest_date or 'none'}",
    )


def handle_cache_refresh(event, start_time):
    """
    Refresh market.db incrementally inside Lambda and upload to S3.

    Invoked by EventBridge Scheduler at 21:45 UTC (Mon-Fri) with payload:
        {"action": "cache_refresh"}
    """
    print("=== Running Lambda Cache Refresh ===")
    cleanup_tmp()
    setup_tmp_dirs()

    # Download existing market.db (if present) and S&P 500 ticker list from S3
    try:
        s3.download_file(BUCKET_NAME, 'market.db', TMP_DB_PATH)
        print(f"Downloaded market.db from S3 ({os.path.getsize(TMP_DB_PATH):,} bytes)")
    except Exception as e:
        print(f"Warning: could not download market.db from S3 (will bootstrap fresh): {e}")

    tickers_path = f'{TMP_DATA_DIR}/sp500_tickers.txt'
    try:
        s3.download_file(BUCKET_NAME, 'sp500_tickers.txt', tickers_path)
        print("Downloaded sp500_tickers.txt from S3")
    except Exception:
        baked_tickers = '/var/task/data/sp500_tickers.txt'
        if os.path.exists(baked_tickers):
            shutil.copyfile(baked_tickers, tickers_path)
            print("Copied fallback sp500_tickers.txt from /var/task/data/")
        else:
            raise RuntimeError("Fatal: sp500_tickers.txt missing in both S3 and /var/task/data/")

    for dirname in ['src', 'config']:
        target = f'/var/task/{dirname}'
        link = f'/tmp/{dirname}'
        if os.path.exists(target) and not os.path.exists(link):
            os.symlink(target, link)

    original_cwd = os.getcwd()
    os.chdir('/tmp')
    try:
        from src.data.loader import fetch_data
        from src.data.cache import get_cache

        with open(tickers_path, 'r') as f:
            tickers = [line.strip() for line in f if line.strip()]

        cache = get_cache()
        cached_tickers = cache.get_cached_tickers()
        period = '1mo' if len(cached_tickers) >= 100 else '5y'
        print(f"Cache has {len(cached_tickers)} tickers; refreshing {len(tickers)} tickers (period={period})")

        data = fetch_data(tickers, period=period, use_cache=True)
        latest_bar_date = get_latest_market_db_date(TMP_DB_PATH)
        db_size = os.path.getsize(TMP_DB_PATH) if os.path.exists(TMP_DB_PATH) else 0
        print(f"Cache refresh complete: loaded={len(data)} tickers, latest_bar_date={latest_bar_date}, db_size={db_size:,} bytes")

        min_db_bytes = 100_000_000
        if db_size < min_db_bytes:
            raise RuntimeError(f"Refusing S3 upload: market.db too small ({db_size:,} bytes < {min_db_bytes:,})")

        s3.upload_file(TMP_DB_PATH, BUCKET_NAME, 'market.db')
        s3.upload_file(tickers_path, BUCKET_NAME, 'sp500_tickers.txt')
        print(f"Uploaded refreshed market.db ({db_size:,} bytes) and sp500_tickers.txt to S3")
    finally:
        os.chdir(original_cwd)

    elapsed = (pt_now() - start_time).total_seconds()
    return {
        'statusCode': 200,
        'body': json.dumps({
            'action': 'cache_refresh',
            'tickers_updated': len(data),
            'latest_bar_date': latest_bar_date,
            'db_size_bytes': db_size,
            'elapsed_seconds': round(elapsed, 2),
        })
    }


def _github_get_sha(repo_path: str) -> str:
    """Get SHA of existing file (or None if not exists)."""
    api_url = f'https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_path}'
    try:
        response = _github_api_request(api_url, 'GET')
        return response.get('sha') if response else None
    except Exception as e:
        print(f"Could not get SHA for {repo_path}: {e}")
        return None


def _github_update_file(local_path: str, repo_path: str, strategy: str, commit_msg: str = None):
    """Update a single file in GitHub repo via API."""
    if not os.path.exists(local_path):
        print(f"File not found: {local_path}")
        return False
    
    # Read local file
    with open(local_path, 'rb') as f:
        content = base64.b64encode(f.read()).decode('utf-8')
    
    # Get current file SHA (if exists)
    sha = _github_get_sha(repo_path)
    
    # Prepare commit message
    if commit_msg is None:
        commit_msg = f'{strategy}: Lambda update {datetime.now().strftime("%Y-%m-%d")}'
    
    # Prepare update
    api_url = f'https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_path}'
    data = {
        'message': commit_msg,
        'content': content,
        'branch': 'main'
    }
    if sha:
        data['sha'] = sha
    
    try:
        _github_api_request(api_url, 'PUT', data)
        print(f"Committed {repo_path} to GitHub")
        return True
    except Exception as e:
        print(f"Failed to commit {repo_path}: {e}")
        return False


def commit_to_github(strategy: str):
    """Commit ledger/snapshot changes to GitHub repo."""
    if not GITHUB_PAT:
        print("WARNING: GITHUB_PAT not set, skipping GitHub commit")
        return False
    
    print("\n=== Committing to GitHub ===")
    
    commit_msg = f'{strategy}: Lambda trade {pt_now().strftime("%Y-%m-%d")}'
    
    # Only commit the ledger (unique per strategy, no conflict risk).
    # Snapshots are computed and committed by snapshot_update.yml (runs after all Lambdas).
    files_to_commit = [
        (f'{TMP_LEDGER_DIR}/ledger_{strategy}.csv', f'data/ledgers/ledger_{strategy}.csv'),
    ]
    
    success_count = 0
    for local_path, repo_path in files_to_commit:
        if os.path.exists(local_path):
            if _github_update_file(local_path, repo_path, strategy, commit_msg):
                success_count += 1
    
    print(f"Committed {success_count}/{len(files_to_commit)} files to GitHub")
    return success_count > 0


def run_snapshot_computation(strategy: str):
    """Run compute_portfolio_snapshot.py for this strategy (same as GitHub Actions).
    
    This recomputes portfolio value from ledger + latest prices in market.db,
    appends a VALUE row to the ledger, and writes per-strategy snapshot JSON.
    """
    print(f"\n=== Computing Portfolio Snapshot ({strategy}) ===")
    import sys
    original_argv = sys.argv
    try:
        sys.argv = ['compute_portfolio_snapshot.py', '--strategy', strategy, '--force']
        from scripts.utils.compute_portfolio_snapshot import main as run_snapshot
        run_snapshot()
    except Exception as e:
        print(f"Snapshot computation failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        sys.argv = original_argv


# ============ Rebalance Logic ============

def should_rebalance_today(strategy: str) -> bool:
    """
    Check if today is a rebalance day.
    Momentum strategy rebalances on 1st-3rd of each month.
    """
    day = pt_now().day
    if strategy == 'momentum':
        return day <= 3
    # For other strategies, always run trading
    return True


# ============ Main Handler ============

def handler(event, context):
    """Lambda entrypoint"""
    start_time = pt_now()
    event = event if isinstance(event, dict) else {}

    # Route cache_refresh invocations cleanly before trading logic
    action = str(event.get('action', '')).strip().lower()
    if action == 'cache_refresh' or str(event.get('strategy', '')).strip().lower() == 'cache_refresh':
        print(f"=== Paper Trader Lambda | {start_time.isoformat()} ===")
        print(f"Action: cache_refresh | Bucket: {BUCKET_NAME}")
        try:
            return handle_cache_refresh(event, start_time)
        except Exception as e:
            print(f"ERROR during cache_refresh: {e}")
            import traceback
            traceback.print_exc()
            return {
                'statusCode': 500,
                'body': json.dumps({'action': 'cache_refresh', 'error': str(e)})
            }

    # Get strategy from event (EventBridge) or env var
    strategy = get_strategy_from_event(event)
    force_stale = bool(event.get('force_stale', False))
    should_trigger_snapshot = bool(event.get('trigger_snapshot', False))
    
    print(f"=== Paper Trader Lambda | {start_time.isoformat()} ===")
    print(f"Strategy: {strategy}")
    print(f"Event: {event}")
    print(f"Bucket: {BUCKET_NAME}")
    print(f"GitHub PAT configured: {'Yes' if GITHUB_PAT else 'No'}")
    
    # Check if this is a rebalance day
    is_rebalance = should_rebalance_today(strategy)
    print(f"Rebalance day: {is_rebalance}")
    
    try:
        # 0. Clean up and setup /tmp/data
        cleanup_tmp()
        setup_tmp_dirs()
        
        # 1. Download data from S3 (market.db, tickers)
        download_from_s3(strategy)
        
        # 1b. Download ledger and snapshot from GitHub (source of truth)
        # This ensures we preserve existing data even if S3 is stale
        download_from_github(strategy)

        # 1c. Stale-data / market-holiday guard: never re-trade on a bar already processed
        db_latest_date = get_latest_market_db_date(TMP_DB_PATH)
        ledger_latest_date = get_latest_ledger_value_date(f'{TMP_LEDGER_DIR}/ledger_{strategy}.csv')
        stale, freshness_msg = is_market_db_stale_for_ledger(db_latest_date, ledger_latest_date)
        print(f"Market freshness check: {freshness_msg}")
        if stale and not force_stale:
            print(f"Skipping {strategy} run: {freshness_msg} (pass force_stale=true to override)")
            elapsed = (pt_now() - start_time).total_seconds()
            return {
                'statusCode': 200,
                'body': json.dumps({
                    'message': 'Skipped: no newer market bar available',
                    'skipped': True,
                    'reason': freshness_msg,
                    'strategy': strategy,
                    'db_latest_date': db_latest_date,
                    'ledger_latest_date': ledger_latest_date,
                    'elapsed_seconds': round(elapsed, 2),
                })
            }
        
        # 2. Change to /tmp so relative paths work for data/
        # Symlink read-only dirs, copy config/ (needs to be writable)
        for dirname in ['models', 'src', 'scripts']:
            target = f'/var/task/{dirname}'
            link = f'/tmp/{dirname}'
            if os.path.exists(target) and not os.path.exists(link):
                os.symlink(target, link)
                print(f"Symlinked {link} -> {target}")
        # Copy config (must be writable to override retrain_daily)
        config_src = '/var/task/config'
        config_dst = '/tmp/config'
        if os.path.exists(config_src) and not os.path.exists(config_dst):
            shutil.copytree(config_src, config_dst)
            print(f"Copied config/ to /tmp/config/")
        
        original_cwd = os.getcwd()
        os.chdir('/tmp')
        print("Changed working directory to /tmp")
        
        try:
            # 3. Run the trading logic
            # Note: main.py enforces monthly rebalance for Momentum while running daily stop-loss/drawdown checks
            print("\n=== Running Trading Logic ===")
            from main import main as run_trading
            import sys
            
            # Disable daily retraining via BOTH env var and /tmp/config/settings.yaml
            os.environ['PAPER_TRADER_DISABLE_RETRAIN'] = 'true'
            os.environ['PAPER_TRADER_CONFIG'] = '/tmp/config/settings.yaml'
            import yaml
            config_path = os.path.join('/tmp', 'config', 'settings.yaml')
            if os.path.exists(config_path):
                with open(config_path) as f:
                    config = yaml.safe_load(f)
                config['model']['retrain_daily'] = False
                with open(config_path, 'w') as f:
                    yaml.dump(config, f, default_flow_style=False)
                print("Disabled retrain_daily for Lambda (using pre-trained model)")
            
            # Set arguments for main.py
            sys.argv = ['main.py', '--mode', 'trade', '--strategy', strategy, '--portfolio', strategy]
            
            # Run trading (main.py enforces rebalance cadence + daily stop-loss/drawdown)
            run_trading()
            
            # 4. Run snapshot computation while CWD is still /tmp
            run_snapshot_computation(strategy)
        finally:
            # 5. Always restore original working directory
            os.chdir(original_cwd)
        
        # 6. Upload to S3 (backup - ledger + per-strategy snapshot only)
        upload_to_s3(strategy)
        
        # 7. Commit to GitHub (for dashboard) - fail loudly if PAT is configured and commit fails
        committed = commit_to_github(strategy)
        if GITHUB_PAT and not committed:
            raise RuntimeError(f"Failed to commit ledger_{strategy}.csv to GitHub")

        # 8. Optional downstream snapshot workflow dispatch (configured on final daily strategy)
        snapshot_dispatched = False
        if should_trigger_snapshot:
            snapshot_dispatched = trigger_snapshot_workflow()
        
        elapsed = (pt_now() - start_time).total_seconds()
        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Trading completed successfully' if is_rebalance else 'Daily VALUE recorded',
                'strategy': strategy,
                'rebalance_day': is_rebalance,
                'snapshot_dispatched': snapshot_dispatched,
                'elapsed_seconds': elapsed
            })
        }
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': str(e)
            })
        }
