"""Reproduce the historical glmnet package in the scoped run's R library."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

from . import core


def library_env():
    library = core.ROOT / 'r-library'
    r_bin = Path(core.config()['rscript']).parent
    env = dict(os.environ, R_LIBS_USER=str(library), R_LIBS=str(library),
               PATH=str(r_bin) + os.pathsep + os.environ['PATH'])
    return library, env


def install(contract):
    library, env = library_env()
    library.mkdir(exist_ok=True)
    cache = core.ROOT / 'cache' / 'skcm_r_source'
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'glmnet_5.0.tar.gz'
    if not archive.is_file():
        temporary = archive.with_suffix('.part')
        with urlopen(contract['source'], timeout=60) as source, temporary.open('wb') as handle:
            shutil.copyfileobj(source, handle)
        if core.sha256(temporary) != contract['sha256']:
            raise RuntimeError('glmnet 5.0 archive checksum differs from CRAN source pin')
        temporary.replace(archive)
    if core.sha256(archive) != contract['sha256']:
        raise RuntimeError(f'Changed glmnet source archive: {archive}')
    rscript = Path(core.config()['rscript'])
    library_path = library / 'glmnet'
    makevars = cache / 'Makevars'
    compiler = Path('/usr/bin/g++')
    if not compiler.is_file():
        raise RuntimeError('Native C++17 compiler unavailable for the run-local glmnet build')
    makevars.write_text(f'CXX17 = {compiler}\nCXX17STD = -std=gnu++17\nCXX17FLAGS = -O2 -g0\n', encoding='utf-8')
    if not (library_path / 'DESCRIPTION').exists():
        # The conda compiler targets a newer libm than the Rocky compute nodes.
        # Link against the native system ABI without altering the conda environment.
        subprocess.run(
            [str(rscript.with_name('R')), 'CMD', 'INSTALL', '--no-multiarch',
             f'--library={library}', str(archive)], check=True,
            env={**env, 'MAKEFLAGS': '-j2', 'R_MAKEVARS_USER': str(makevars)},
        )
    expression = """
      stopifnot(as.character(packageVersion("glmnet")) == "5.0")
      stopifnot(normalizePath(find.package("glmnet")) == normalizePath(file.path(Sys.getenv("R_LIBS_USER"), "glmnet")))
      jsonlite::toJSON(list(R=R.version.string, glmnet=as.character(packageVersion("glmnet")),
          survival=as.character(packageVersion("survival")), ties="breslow"), auto_unbox=TRUE) |> cat()
    """
    runtime = json.loads(subprocess.check_output([str(rscript), '--vanilla', '-e', expression], text=True, env=env))
    return {**runtime, 'archive': core.record(archive), 'makevars': core.record(makevars),
            'compiler': subprocess.check_output([str(compiler), '--version'], text=True).splitlines()[0],
            'package': [core.record(library_path / name) for name in ('DESCRIPTION', 'libs/glmnet.so')]}
