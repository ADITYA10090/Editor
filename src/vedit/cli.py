"""vedit command line interface."""

import click

from . import db
from .ingest import ingest as run_ingest
from .media import MediaError
from .render import RenderError
from .render import render as run_render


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
@click.argument("url")
def ingest(url):
    """Download YOUTUBE_URL and record it in the manifest."""
    conn = db.connect()
    try:
        result = run_ingest(conn, url)
    except MediaError as exc:
        raise click.ClickException(str(exc))
    finally:
        conn.close()

    if result.already_ingested:
        click.echo("already ingested")

    click.echo(f"video_id: {result.video_id}")
    click.echo(f"duration: {_fmt_duration(result.duration_seconds)} ({result.duration_seconds}s)")
    click.echo(f"sha256:   {result.sha256}")
    click.echo(f"path:     {result.local_path}")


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


@cli.command()
def status():
    """Show every manifest entry and its job states."""
    conn = db.connect()
    try:
        rows = conn.execute(
            """
            SELECT m.video_id, m.duration_seconds, m.local_path,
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

    header = f"{'VIDEO_ID':<14} {'DURATION':>8}  {'STAGE':<8} {'STATE':<8} {'ATTEMPTS':>8}  ARTIFACT"
    click.echo(header)
    click.echo("-" * len(header))
    for row in rows:
        click.echo(
            f"{row['video_id']:<14} {_fmt_duration(row['duration_seconds']):>8}  "
            f"{row['stage'] or '-':<8} {row['state'] or '-':<8} "
            f"{row['attempts'] if row['attempts'] is not None else '-':>8}  "
            f"{row['artifact_path'] or '-'}"
        )


if __name__ == "__main__":
    cli()
