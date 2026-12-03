# swx-flare-forecast

Solar flare forecasting with honest evaluation and live prospective verification.

## Status

Phase 0: data archiver, contract tests, CI.

## Data

`data/raw/swpc/` is filled by a scheduled GitHub Action that archives NOAA SWPC GOES
X-ray flux and flare events. SWPC serves only a rolling 7-day window, so this archive
is the only long-run record we have of what the live feed showed.

See `docs/data-notes.md` for findings about the feed.

## Development

    pip install -e ".[dev]"
    ruff check . && ruff format --check .
    pytest -m "not live"      # offline tests
    pytest -m live            # hits the real feed

## License

TBD
