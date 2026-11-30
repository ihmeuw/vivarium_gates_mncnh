from pathlib import Path
from typing import Optional, Tuple

import click
from loguru import logger
from vivarium.engine.framework.utilities import handle_exceptions

from vivarium_gates_mncnh.constants import metadata, paths
from vivarium_gates_mncnh.tools import build_artifacts, configure_logging_to_terminal


@click.command()
@click.option(
    "-l",
    "--location",
    default="all",
    show_default=True,
    type=click.Choice(metadata.LOCATIONS + ["all"]),
    help=(
        "Location for which to make an artifact. Note: prefer building archives on the cluster.\n"
        'If you specify location "all" you must be on a cluster node.'
    ),
)
@click.option(
    "--years",
    default=None,
    help=(
        "Years for which to make an artifact. Can be a single year or 'all'. \n"
        "If not specified, make for most recent year."
    ),
)
@click.option(
    "-o",
    "--output-dir",
    default=str(paths.ARTIFACT_ROOT),
    show_default=True,
    type=click.Path(),
    help="Specify an output directory. Directory must exist.",
)
@click.option(
    "-a", "--append", is_flag=True, help="Append to the artifact instead of overwriting."
)
@click.option("-r", "--replace-keys", multiple=True, help="Specify keys to overwrite")
@click.option(
    "--resume",
    is_flag=True,
    help=(
        "Resume the previous '-l all' build in the output directory, rerunning only "
        "the locations that did not finish. Applies to on-cluster '-l all' builds only."
    ),
)
@click.option(
    "-y",
    "--yes",
    "assume_yes",
    is_flag=True,
    help=(
        "Answer yes when an artifact already exists (delete and rebuild it, or regenerate "
        "the keys given with -r), so the command can run without a terminal."
    ),
)
@click.option(
    "--caps-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Folder of LBWSG RR caps, <location>.csv. Defaults to the one in the source tree.",
)
@click.option(
    "--pafs-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Folder of calculated LBWSG PAFs, <location>/<file>.parquet. Defaults to the one "
        "in the source tree."
    ),
)
@click.option(
    "--preterm-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Folder of late neonatal preterm prevalence, <location>/<file>.parquet. Defaults "
        "to the one in the source tree."
    ),
)
@click.option(
    "--stillbirth-rrs",
    type=click.Path(path_type=Path),
    default=None,
    help="IV iron stillbirth RR file. Defaults to the one in the source tree.",
)
@click.option("-v", "verbose", count=True, help="Configure logging verbosity.")
@click.option(
    "--pdb",
    "with_debugger",
    is_flag=True,
    help="Drop into python debugger if an error occurs.",
)
def make_artifacts(
    location: str,
    years: Optional[str],
    output_dir: str,
    append: bool,
    replace_keys: Tuple[str, ...],
    resume: bool,
    assume_yes: bool,
    caps_dir: Optional[Path],
    pafs_dir: Optional[Path],
    preterm_dir: Optional[Path],
    stillbirth_rrs: Optional[Path],
    verbose: int,
    with_debugger: bool,
) -> None:
    configure_logging_to_terminal(verbose)
    # A pipeline writes these generated files to its own output folder and names them
    # here. The loader reads the paths module when it loads a key, so setting it before
    # the build is enough for a build in this process.
    generated_inputs = {
        "LBWSG_RR_CAPS_DIR": caps_dir,
        "CALCULATED_PAFS_DIR": pafs_dir,
        "PRETERM_PREVALENCE_DIR": preterm_dir,
        "IV_IRON_STILLBIRTH_RRS_CSV": stillbirth_rrs,
    }
    given = {name: path for name, path in generated_inputs.items() if path is not None}
    if given and location == "all":
        # An "all" build on the cluster builds each location in its own process.
        raise click.UsageError(
            "--caps-dir, --pafs-dir, --preterm-dir and --stillbirth-rrs apply only to a "
            "single location (-l LOCATION)."
        )
    for name, path in given.items():
        logger.info(f"Reading {name} from {path}.")
        setattr(paths, name, path)
    main = handle_exceptions(build_artifacts, logger, with_debugger=with_debugger)
    main(
        location,
        years,
        output_dir,
        append or replace_keys,
        replace_keys,
        verbose,
        resume,
        assume_yes,
    )
