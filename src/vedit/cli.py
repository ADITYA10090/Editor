"""vedit command line interface."""

from pathlib import Path

import click

from . import db
from .ingest import IngestError
from .ingest import ingest_file as run_ingest_file
from .ingest import ingest_url as run_ingest_url
from .media import MediaError
from .render import RenderError
from .render import render as run_render
from .sync import sync_fetched as run_sync_fetched


def _fmt_duration(seconds) -> str:
    if seconds is None:
        return "-"
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


@click.group()
@click.version_option(package_name="vedit")
def cli():
    """Automated video-editing pipeline."""


@cli.command()
@click.argument("url_arg", metavar="[URL]", required=False)
@click.option("--url", "url_opt", help="Source URL to download with yt-dlp.")
@click.option(
    "--file",
    "file_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Ingest a file already on disk instead of downloading.",
)
@click.option(
    "--video-id",
    help="Video id to file this under. Required with --file.",
)
def ingest(url_arg, url_opt, file_path, video_id):
    """Bring a source video in and record it in the manifest.

    Either download it (URL or --url) or adopt a local file (--file), which is
    how ingest runs where the network is unavailable.
    """
    url = url_arg or url_opt
    if url and file_path:
        raise click.UsageError("pass a URL or --file, not both")
    if not url and not file_path:
        raise click.UsageError("pass a URL or --file")
    if file_path and not video_id:
        raise click.UsageError("--file requires --video-id")

    conn = db.connect()
    try:
        if file_path:
            result = run_ingest_file(conn, file_path, video_id)
        else:
            result = run_ingest_url(conn, url)
    except (IngestError, MediaError) as exc:
        raise click.ClickException(str(exc))
    finally:
        conn.close()

    if result.already_ingested:
        click.echo("already ingested")

    click.echo(f"video_id:  {result.video_id}")
    click.echo(f"format:    {result.extension}")
    click.echo(f"duration:  {_fmt_duration(result.duration_seconds)} ({result.duration_seconds}s)")
    click.echo(f"sha256:    {result.sha256}")
    click.echo(f"path:      {result.local_path}")


@cli.command()
@click.argument("video_id")
def render(video_id):
    """Render VIDEO_ID to store/render/<video_id>.mp4."""
    conn = db.connect()
    try:
        result = run_render(conn, video_id)
    except (RenderError, MediaError) as exc:
        raise click.ClickException(str(exc))
    finally:
        conn.close()

    if result.already_rendered:
        click.echo("already rendered")
    click.echo(f"output: {result.artifact_path}")


@cli.command("sync-fetched")
@click.option(
    "--manifests-root",
    default=".",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory containing the manifests/ folder (default: cwd).",
)
def sync_fetched_cmd(manifests_root):
    """Ingest anything CI has fetched into the HF cache but the store lacks."""
    conn = db.connect()
    try:
        results = run_sync_fetched(conn, manifests_root, on_event=click.echo)
    except (IngestError, MediaError) as exc:
        raise click.ClickException(str(exc))
    finally:
        conn.close()

    if not results:
        click.echo("no manifests found — has the fetch workflow run?")
        return

    synced = [r for r in results if not r.skipped and r.error is None]
    skipped = [r for r in results if r.skipped]
    failed = [r for r in results if r.error is not None]
    click.echo(f"\n{len(synced)} ingested, {len(skipped)} already present, {len(failed)} failed")
    if failed:
        raise click.ClickException(
            "failed: " + ", ".join(f"{r.video_id} ({r.error})" for r in failed)
        )


@cli.command()
def status():
    """Show every manifest entry and its job states."""
    conn = db.connect()
    try:
        rows = conn.execute(
            """
            SELECT m.video_id, m.format, m.duration_seconds, m.local_path,
                   j.stage, j.state, j.attempts, j.artifact_path
            FROM manifest m
            LEFT JOIN jobs j ON j.video_id = m.video_id
            ORDER BY m.downloaded_at, j.id
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        click.echo("manifest is empty — run `vedit ingest <url>`")
        return

    header = (
        f"{'VIDEO_ID':<14} {'FMT':<5} {'DURATION':>8}  "
        f"{'STAGE':<8} {'STATE':<8} {'ATTEMPTS':>8}  ARTIFACT"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for row in rows:
        click.echo(
            f"{row['video_id']:<14} {row['format'] or '-':<5} "
            f"{_fmt_duration(row['duration_seconds']):>8}  "
            f"{row['stage'] or '-':<8} {row['state'] or '-':<8} "
            f"{row['attempts'] if row['attempts'] is not None else '-':>8}  "
            f"{row['artifact_path'] or '-'}"
        )


if __name__ == "__main__":
    cli()
